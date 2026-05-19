import os


def _paths(csv_name):
    root = os.getenv("MEDSEG_TARGET_ROOT") or os.getenv("MEDSEG_DATA_ROOT")
    return {
        "root": root,
        "pretrained_model": os.getenv("MEDSEG_MODEL_PATH"),
        "ts_csv": [os.path.join(root, csv_name)] if root else [],
    }


def _riga(site, tent=False):
    config = _paths(f"MESSIDOR_{site}_test.csv")
    config.update(num_classes=2, tag=f"{site}_test")
    if tent:
        config.update(
            arch="unet_2d", batch_size=8, continue_training=False, gpu=[0],
            initial_lr=0.001, log_folder=os.getenv("MEDSEG_OUTPUT_DIR"), manualseed=100,
            model_episodic=False, num_threads=0, optim_steps=2, optimizer="Adam",
            patch_size=[512, 512],
        )
    else:
        config.update(tr_csv=config["ts_csv"].copy(), patch_size=(512, 512))
    return config


def _prostate(site, episodic=False):
    config = _paths(f"{site}_all.csv")
    config.update(
        num_classes=1, model_episodic=episodic, tr_csv=config["ts_csv"].copy(),
        patch_size=(384, 384), tag=f"Prostate_RUNMC2{site}", batch_size=16,
        loss_dict=["bn_loss", {"layers": 9, "alpha": 0.01}],
    )
    return config


Base1_config = _riga("Base1")
Base2_config = _riga("Base2")
Base3_config = _riga("Base3")
Base1_tent_config = _riga("Base1", tent=True)
Base2_tent_config = _riga("Base2", tent=True)
Base3_tent_config = _riga("Base3", tent=True)
Prostate_RUNMC2BMC_config = _prostate("BMC")
Prostate_RUNMC2BIDMC_config = _prostate("BIDMC", episodic=True)
Prostate_RUNMC2HK_config = _prostate("HK")
Prostate_RUNMC2UCL_config = _prostate("UCL")
Prostate_RUNMC2I2CVB_config = _prostate("I2CVB")

