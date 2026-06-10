from settings.robustbench.utils import clean_accuracy as accuracy
from settings import tent
from settings import norm
import torch.optim as optim
import logging
logger = logging.getLogger(__name__)
logger.info("test-time adaptation: TENT")

def setup_tent(model):
    model = tent.configure_model(model)
    params, param_names = tent.collect_params(model)
    optimizer = setup_optimizer(params)
    tent_model = tent.Tent(model, optimizer,
                           steps=1,
                           episodic=False)
    logger.info(f"model for adaptation: %s", model)
    logger.info(f"params for adaptation: %s", param_names)
    logger.info(f"optimizer for adaptation: %s", optimizer)
    return tent_model
def setup_norm(model):
    norm_model = norm.Norm(model)
    logger.info(f"model for adaptation: %s", model)
    stats, stat_names = norm.collect_stats(model)
    logger.info(f"stats for adaptation: %s", stat_names)
    return norm_model
def setup_optimizer(params):

    return optim.Adam(params,
                lr=0.0005,
                betas=(0.5, 0.999),
                weight_decay=0.0001)
