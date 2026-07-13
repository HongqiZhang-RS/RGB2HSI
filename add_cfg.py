from detectron2.config import CfgNode as CN

def add_focal_ce(cfg):
    # create the sub‑node if it doesn’t already exist
    cfg.MODEL.ROI_BOX_HEAD.USE_FOCAL_CE = CN()
    # add our new options, with defaults
    cfg.MODEL.ROI_BOX_HEAD.USE_FOCAL_CE  = False

def add_loss_recon(cfg):
    cfg.MODEL.LOSS_RECON = 0.01

def add_loss_discriminator(cfg):
    cfg.MODEL.LOSS_DISCRIMINATOR = 0.01

def add_loss_seg(cfg):
    cfg.MODEL.LOSS_SEG = 0.01

def add_loss_sali(cfg):
    cfg.MODEL.LOSS_SALI = 0.01

def add_loss_calibration(cfg):
    cfg.MODEL.LOSS_CALIBRATION = 0.01

def add_rbf_sigma_scale(cfg):
    cfg.MODEL.RBF_SIGMA_SCALE = 1.5

def add_rbf_k(cfg):
    cfg.MODEL.RBF_K = 48




