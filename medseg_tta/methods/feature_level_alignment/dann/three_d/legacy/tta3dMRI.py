from medseg_tta.common.brats import run
from medseg_tta.methods.feature_level_alignment.dann.common.replay import adapt, prepare

if __name__ == "__main__":
    run("SF-DANN with Gaussian feature replay", prepare, adapt)
