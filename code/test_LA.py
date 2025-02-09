import os
import argparse
import torch
from networks.vnet import VNet
from test_util import test_all_case,test_all_case_one

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='../data/2018LA_Seg_Training Set/', help='Name of Experiment')
parser.add_argument('--model', type=str,  default='vnet_supervisedonly_dp', help='model_name')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
FLAGS = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu
snapshot_path = "../model/"+FLAGS.model+"/"
test_save_path = "../model/prediction/"+FLAGS.model+"_post/"
if not os.path.exists(test_save_path):
    os.makedirs(test_save_path)

num_classes = 2

with open(FLAGS.root_path + '/../test.list', 'r') as f:
    image_list = f.readlines()
image_list = [FLAGS.root_path +item.replace('\n', '')+"/mri_norm2.h5" for item in image_list]


def test_calculate_metric(epoch_num):
    net1 = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=False).cuda()
    net2 = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=False).cuda()
    save_mode_path = os.path.join(snapshot_path, 'iter_' + str(epoch_num) + '.pth')
    checkpoint = torch.load(save_mode_path)
    net1.load_state_dict(checkpoint['ema_model_state_dict'])
    net2.load_state_dict(checkpoint['ema_aux_model_state_dict'])
    print("init weight from {}".format(save_mode_path))
    net1.eval()
    net2.eval()

    avg_metric = test_all_case(net1, net2, image_list, num_classes=num_classes,
                               patch_size=(112, 112, 80), stride_xy=18, stride_z=4,
                               save_result=True, test_save_path=test_save_path)

    return avg_metric

def test_calculate_metric_one(epoch_num):
    net = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=False).cuda()
    save_mode_path = os.path.join(snapshot_path, 'iter_' + str(epoch_num) + '.pth')
    checkpoint = torch.load(save_mode_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    print("init weight from {}".format(save_mode_path))
    net.eval()

    avg_metric = test_all_case_one(net,image_list, num_classes=num_classes,
                               patch_size=(112, 112, 80), stride_xy=18, stride_z=4,
                               save_result=True, test_save_path=test_save_path)
    return avg_metric


if __name__ == '__main__':
    metric1 = test_calculate_metric(5000)
    metric2 = test_calculate_metric_one(5000)
    print("metric1: ",metric1,"\n metric2:",metric2)
    #print(metric2)