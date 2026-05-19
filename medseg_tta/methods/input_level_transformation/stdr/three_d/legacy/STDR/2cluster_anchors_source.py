import os
import numpy as np
from sklearn.metrics.cluster import normalized_mutual_info_score
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import argparse

from utils.clustering import run_kmeans



def main():
    parser = argparse.ArgumentParser(description="cluster STDR source anchors")
    parser.add_argument(
        "--features-path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
    )
    parser.add_argument("--ncentroids", type=int, default=30)
    args = parser.parse_args()
    seed = 36
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    CAU = torch.load(args.features_path)
    print("CAU.shape = ", CAU.shape)
    x = np.reshape(CAU, (CAU.shape[0], CAU.shape[1] * CAU.shape[2])).astype('float32')
    print("CAU.shape = ", x.shape)

    ncentroids = args.ncentroids
    cluster_centroids, cluster_index, cluster_loss = run_kmeans(x, ncentroids, verbose=True)

    print("cluster_centroids = ",cluster_centroids)
    print("len(cluster_centroids) = ", len(cluster_centroids))
    print("len(cluster_index) = ",len(cluster_index))
    print("cluster_loss = ",cluster_loss)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(cluster_centroids, os.path.join(args.output_dir, 'centroids_%d.pkl' % ncentroids))


if __name__ == '__main__':
    main()
