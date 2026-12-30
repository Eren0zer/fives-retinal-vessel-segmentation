"""Quality-aware loss/metrics with the existing transactional epoch machinery."""
import math
import torch
from .contract import verify_contract, verify_sources, verify_execution
from .batch_audit import BatchAudit
from .losses import QualityObjective
from benchmark.trainer import Trainer
from utils.metrics import get_metrics
from utils.training_state import commit_epoch


class QualityTrainer(Trainer):
    def __init__(self, model, cfg, contract, train_loader, val_loader, device, resume=None):
        verify_sources(cfg)
        verify_contract(cfg, contract)
        verify_execution(cfg, model, device)
        if model.arm != cfg['quality']['arm']:
            raise ValueError('Model arm differs from configuration')
        self.resources = None
        if cfg['quality']['execution_kind'] == 'pilot':
            from .resources import ResourceProbe
            self.resources = ResourceProbe()
        self.quality_contract = contract
        self.objective = QualityObjective(cfg['quality']['positive_weights']).to(device)
        # The base initializer owns run creation, lock, optimizer and restoration.
        super().__init__(model, cfg, self.objective, train_loader, val_loader, device, resume=resume)

    def _train_epoch(self, epoch):
        self.model.train()
        audit = BatchAudit(self.quality_contract.fit_names)
        totals = {'train_loss': 0.0, 'train_segmentation_loss': 0.0, 'train_quality_loss': 0.0}
        for batch in self.train_loader:
            audit.add(batch)
            image = batch['image'].to(self.device)
            mask = batch['mask'].to(self.device)
            targets = batch['quality'].to(self.device)
            self.optimizer.zero_grad()
            with torch.autocast(device_type=self.device.type, enabled=self.CFG.amp):
                output = self.model.forward_with_quality(image)
                loss = self.objective(output, mask, targets)
            if not torch.isfinite(loss.total):
                raise FloatingPointError('Nonfinite quality training loss')
            if self.CFG.amp:
                self.scaler.scale(loss.total).backward()
                with self.optimizer_counters.attempt():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            else:
                loss.total.backward()
                with self.optimizer_counters.attempt():
                    self.optimizer.step()
            for key, value in zip(totals, loss):
                totals[key] += float(value.detach())
            if self.resources is not None:
                self.resources.observe()
        self.lr_scheduler.step()
        stats = {key: value / len(self.train_loader) for key, value in totals.items()}
        stats.update(audit.finish())
        return stats

    def _valid_epoch(self, epoch):
        self.model.eval()
        self._reset_metrics()
        losses = [0.0, 0.0, 0.0]
        confusion = torch.zeros(3, 4, dtype=torch.int64)
        with torch.no_grad():
            for batch in self.val_loader:
                image = batch['image'].to(self.device)
                mask = batch['mask'].to(self.device)
                targets = batch['quality'].to(self.device)
                with torch.autocast(device_type=self.device.type, enabled=self.CFG.amp):
                    output = self.model.forward_with_quality(image)
                    parts = self.objective(output, mask, targets)
                for index, value in enumerate(parts):
                    losses[index] += float(value)
                metrics = get_metrics(output.segmentation_logits, mask, threshold=self.CFG.threshold)
                if not all(math.isfinite(float(value)) for value in metrics.values()):
                    raise FloatingPointError('Nonfinite validation segmentation metric')
                self._metrics_update(*metrics.values())
                if self.resources is not None:
                    self.resources.observe()
                if output.quality_logits is not None:
                    predicted = (output.quality_logits.sigmoid() >= 0.5).cpu()
                    actual = targets.bool().cpu()
                    confusion[:, 0] += (predicted & actual).sum(0)
                    confusion[:, 1] += (~predicted & actual).sum(0)
                    confusion[:, 2] += (~predicted & ~actual).sum(0)
                    confusion[:, 3] += (predicted & ~actual).sum(0)
        results = dict(self._metrics_ave())
        results.update(val_loss=losses[0] / len(self.val_loader),
                       val_segmentation_loss=losses[1] / len(self.val_loader),
                       val_quality_loss=losses[2] / len(self.val_loader))
        if self.CFG['quality']['arm'] != 'A2':
            for attribute, values in zip(('IC', 'Blur', 'LC'), confusion.tolist()):
                true_positive, false_negative, true_negative, false_positive = values
                positives = true_positive + false_negative
                negatives = true_negative + false_positive
                balanced = ''
                if positives and negatives:
                    balanced = 0.5 * (true_positive / positives + true_negative / negatives)
                results['quality_' + attribute + '_balanced_accuracy'] = balanced
                results['quality_' + attribute + '_positive_support'] = positives
                results['quality_' + attribute + '_negative_support'] = negatives
        return results

    def train(self, stop_after_epoch=None):
        end = self.CFG.epochs if stop_after_epoch is None else stop_after_epoch
        try:
            if stop_after_epoch is not None and self.CFG['quality']['execution_kind'] != 'synthetic':
                raise ValueError('Boundary interruption is reserved for synthetic checks')
            if not self.start_epoch <= end <= self.CFG.epochs:
                raise ValueError('Invalid epoch boundary')
            for epoch in range(self.start_epoch, end + 1):
                verify_sources(self.CFG)
                self.optimizer_counters.begin_epoch(epoch, len(self.train_loader))
                training = self._train_epoch(epoch)
                counts = self.optimizer_counters.finish_epoch()
                results = self._valid_epoch(epoch)
                row = {'epoch': epoch, **results, **training}
                self.metrics_history.append(row)
                improved = results['F1'] > self.best_f1
                if improved:
                    self.best_f1 = float(results['F1'])
                    self.best_epoch = epoch
                verify_sources(self.CFG)
                commit_epoch(self, epoch, improved)
                self.writer.add_scalar('quality/total_loss', training['train_loss'], epoch)
                self.writer.add_scalar('validation/F1', results['F1'], epoch)
                for name in ('attempts', 'successful_updates', 'amp_skipped'):
                    self.writer.add_scalar('optimizer/' + name, counts[name], epoch)
            return {'first_epoch': self.start_epoch, 'last_epoch': self.last_epoch,
                    'optimizer_step_totals': dict(self.optimizer_counters.totals),
                    'execution_kind': self.CFG['quality']['execution_kind']}
        finally:
            try:
                self.writer.flush()
                self.writer.close()
            finally:
                self.optimizer_counters.close()
                self.run_lock.close()
