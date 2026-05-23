import os
import time
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from procedures import preprocedure
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from utils import logger
from utils.visualizer import Visualizer

if __name__ == '__main__':
    train_options = TrainOptions()
    opt = train_options.opt
    preprocedure(opt)
    train_options.print_options(opt)

    logger.info('Current training name: ' + opt.name)
    logger.info('Current training secondary name: ' + opt.secondary_dirname)

    dataset = create_dataset(opt)
    dataset_size = len(dataset)
    logger.info('The number of training images = %d' % dataset_size)

    model = create_model(opt)
    model.setup()

    visualizer = Visualizer(opt)
    total_iters = 0

    for epoch in range(opt.epochs_num):
        epoch_start_time = time.time()
        iter_data_time = time.time()
        epoch_iter = 0
        visualizer.reset()

        for _ in range(opt.sample_repeat):
            for i, data in enumerate(dataset):
                iter_start_time = time.time()
                t_data = iter_start_time - iter_data_time if total_iters % opt.print_freq == 0 else 0

                total_iters += opt.batch_size
                epoch_iter += opt.batch_size

                model.set_input(data)
                model.optimize_parameters()

                if total_iters % opt.display_freq == 0:
                    save_result = total_iters % opt.update_html_freq == 0
                    model.compute_visuals()
                    visualizer.display_current_results(model.get_current_visuals(), epoch, save_result)

                if total_iters % opt.print_freq == 0:
                    losses = model.get_current_losses()
                    t_comp = (time.time() - iter_start_time) / opt.batch_size
                    visualizer.print_current_losses(epoch, epoch_iter, losses, t_comp, t_data)
                    if opt.display_id > 0:
                        visualizer.plot_current_losses(epoch, float(epoch_iter) / (dataset_size * opt.sample_repeat),
                                                       losses)

                iter_data_time = time.time()

        model.update_learning_rate()

        if epoch % opt.save_epoch_freq == 0:
            logger.info('saving the model at the end of epoch %d, iters %d' % (epoch, total_iters))
            model.save_networks('last')
            model.save_networks(epoch)

        logger.info('End of epoch %d / %d \t Time Taken: %d sec' % (epoch, opt.epochs_num, time.time() - epoch_start_time))

    logger.info('Training process finishes')
    model.save_networks('last')
