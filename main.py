import os
#os.environ["PYTORCH_DISABLE_DYNAMO"] = "1"   # 关闭 torch.compile/TorchDynamo 的字节码改写
#os.environ["WANDB_DISABLED"] = "true"        # 继续禁用 wandb，避免再次插手
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'  
import torch
import argparse
from torch.backends import cudnn
from models.CMPANet import build_net
from train import _train
from eval import _eval
import random
import numpy as np
from get_parameter_number import get_parameter_number
######### Set Seeds ###########
random.seed(9527)
np.random.seed(9527)
torch.manual_seed(9527)
torch.cuda.manual_seed_all(9527)
os.environ['PYTHONHASHSEED'] = str(9527)
# CUDNN
cudnn.benchmark = True
#torch.set_float32_matmul_precision("high")
#torch.backends.cudnn.allow_tf32 = True
#torch.backends.cudnn.deterministic = True
#torch.backends.cudnn.benchmark = False
def main(args):
    
    if not os.path.exists('results/'):
        os.makedirs(args.model_save_dir)
    if not os.path.exists('results/' + args.model_name + '/'):
        os.makedirs('results/' + args.model_name + '/')
    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

    model = build_net(args.model_name)
    get_parameter_number(model)
    # print(model)
    if torch.cuda.is_available():
        model.cuda()
    if args.mode == 'train':
        _train(model, args)

    elif args.mode == 'test':
        _eval(model, args)


if __name__ == '__main__':
    #import multiprocessing as mp
    #mp.set_start_method("spawn", force=True)  # 保险起见
    parser = argparse.ArgumentParser()

    # Directories
    parser.add_argument('--model_name', default='CMPANet_s', choices=['CMPANet_t', 'CMPANet_l', 'CMPANet_s', 'CMPANet_b'], type=str)
    parser.add_argument('--data_dir', type=str, default='')
    parser.add_argument('--mode', default='train', choices=['train', 'test'], type=str)


    # Train
    parser.add_argument('--batch_size', type=int, default = 4) # 12 for small,8 for middle, 4 for big
    parser.add_argument('--learning_rate', type=float, default = 1e-3)
    parser.add_argument('--weight_decay', type=float, default = 0.05)
    parser.add_argument('--num_epoch', type=int, default = 100)
    parser.add_argument('--print_freq', type=int, default = 500)
    parser.add_argument('--num_worker', type=int, default = 4)
    parser.add_argument('--save_freq', type=int, default = 1)
    parser.add_argument('--valid_freq', type=int, default = 1)
    parser.add_argument('--warmup_epochs', type=int, default=3,help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--resume', type=str, default ='')
    parser.add_argument('--gamma', type=float, default = 0.5)
    parser.add_argument('--lr_steps', type=list, default = [(x+1) * 50 for x in range(100//50)])

    # Test
    parser.add_argument('--test_model', type=str, default='')
    #parser.add_argument('--save_image', type=bool, default=False, choices=[True, False])
    
    args = parser.parse_args()
    args.model_save_dir = os.path.join('results/WHD50/wO_MAF/', args.model_name, 'weights/')
    args.result_dir = os.path.join('results/WHD50/wO_MAF/', args.model_name, 'result_image/')
    #if not os.path.exists(args.model_save_dir):
    #    os.makedirs(args.model_save_dir)
    print(args)
    main(args)
