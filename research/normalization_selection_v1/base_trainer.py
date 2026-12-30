"""Isolated constructor using the versioned macro-Dice journal; no legacy mutation."""
import os,torch
import torch.backends.cudnn as cudnn
from pathlib import Path
from torch.utils import tensorboard
from utils.helpers import dir_exists,get_instance
from utils.split_manifest import file_sha256
from utils.optimizer_counters import OptimizerCounters
from research.normalization_selection_v1 import safety as run_safety
from research.normalization_selection_v1.state import RunLock,restore_training,capture_rng,restore_rng

class Trainer:
    def __init__(self, model, CFG, loss, train_loader, val_loader, device, resume=None):
        run_safety.check_training_request(CFG, resume=resume)
        self.run_identity = None
        if resume is None:
            self.run_identity = run_safety.claim_new_run(CFG)
        self.run_lock = RunLock(CFG.save_dir)
        try:
            self._initialize(model, CFG, loss, train_loader, val_loader, device, resume)
        except BaseException:
            if hasattr(self, 'optimizer_counters'):
                self.optimizer_counters.close()
            if hasattr(self, 'writer'):
                self.writer.close()
            self.run_lock.close()
            raise

    def _initialize(self, model, CFG, loss, train_loader, val_loader, device, resume):
        self.CFG = CFG
        self.device = torch.device(device)
        if self.CFG.amp is True:
            self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        self.loss = loss
       
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = get_instance(
            torch.optim, "optimizer", CFG, self.model.parameters())
        self.optimizer_counters = OptimizerCounters(self.optimizer, amp=CFG.amp)
        self.lr_scheduler = get_instance(
            torch.optim.lr_scheduler, "lr_scheduler", CFG, self.optimizer)
        # start_time = datetime.now().strftime('%y%m%d%H%M%S')
        self.checkpoint_dir = os.path.join(
            CFG.save_dir, self.CFG['dataset']['type'], self.CFG['loss']['type']) # Note: changed the directory structure because of the OOD training.
        if not Path(self.checkpoint_dir).resolve().is_relative_to(Path(CFG.save_dir).resolve()):
            raise ValueError('Checkpoint directory escapes its run')
        dir_exists(self.checkpoint_dir)
        
        # All arms share seeds and input shape; disable autotuner-driven
        # algorithm selection to improve run-to-run reproducibility.
        cudnn.benchmark = False
        self.best_score = -1.0
        self.best_epoch = None
        self.metrics_history = []
        self.start_epoch = 1
        self.last_epoch = 0
        self.resume_pointer = None
        self.run_identity_sha256 = file_sha256(Path(CFG.save_dir) / 'run_identity.json')
        if resume is not None:
            self.run_identity = restore_training(self, resume, run_safety.ROOT)
            restored_rng = capture_rng(self.device)
            try:
                self.writer = tensorboard.SummaryWriter(log_dir=self.checkpoint_dir, purge_step=self.start_epoch)
            finally:
                restore_rng(restored_rng, self.device)
        else:
            self.writer = tensorboard.SummaryWriter(log_dir=self.checkpoint_dir)

