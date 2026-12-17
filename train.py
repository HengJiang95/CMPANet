import os
import torch
from utils import Adder, Timer, check_lr
from torch.utils.tensorboard import SummaryWriter
from valid import _valid
from loss.losses import CharbonnierLoss
from tqdm import tqdm
from models.Radon_Transform import A, filters
from data.data_load import train_dataloader, valid_dataloader
from pytorch_gradual_warmup_lr.warmup_scheduler import GradualWarmupScheduler

def _train(model, args):
    ############# loss ############################
    criterion_char = CharbonnierLoss()  # 构造L1损失函数 CharbonnierLoss
    criterion_char = criterion_char.cuda()
    
    criterionL1 = torch.nn.L1Loss()
    criterionL1 = criterionL1.cuda()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=args.weight_decay,eps=1e-8)

    train_loader = train_dataloader(args)
    valid_loader = valid_dataloader(args) 

    max_iter = len(train_loader)  # 最大迭代次数是数据的长度,因为每次迭代四次
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epoch-args.warmup_epochs, eta_min=1e-6)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=args.warmup_epochs, after_scheduler=scheduler_cosine)
    scheduler.step()
    epoch = 1
    if args.resume:
        state = torch.load(args.resume)
        epoch = state['epoch']
        optimizer.load_state_dict(state['optimizer'])  # 加载优化器的状态
        scheduler.load_state_dict(state['scheduler'])  # 加载学习率调度器的状态
        torch.set_rng_state(state['rng_state'])  # 恢复随机数生成器
        model.load_state_dict(state['model'])  # 加载模型
        print('Resume from %d' % epoch)
        epoch += 1

    writer = SummaryWriter()  # 实例化摘要和文件
    epoch_total_adder = Adder()
    epoch_pixel_adder = Adder()
    
    iter_total_adder = Adder()
    iter_pixel_adder = Adder()
    
    epoch_timer = Timer('m')  # 周期时间
    iter_timer = Timer('m')  # 迭代时间
    best_psnr = -1

    for epoch_idx in range(epoch, args.num_epoch + 1):
        progress_bar = tqdm(enumerate(train_loader), desc=f"Epoch {epoch_idx}/{args.num_epoch + 1}", total=len(train_loader))
        epoch_timer.tic()
        iter_timer.tic()
        for iter_idx,(label, input,class_label) in progress_bar:

            input_img = input.type(torch.FloatTensor).cuda()
            label_img = label.type(torch.FloatTensor).cuda()

            optimizer.zero_grad(set_to_none=True)  # 将梯度置零
            model.train()
            sino_meas = A(input_img)
            pred_img,_   = model(sino_meas)  # 将张量输入模型
            ya, (yh, yv, yd) = model.wavedec(label_img)
            label_img2 = torch.cat([ya, yh, yv, yd], dim=1)

            ya, (yh, yv, yd) = model.wavedec(label_img2)
            label_img4 = torch.cat([ya, yh, yv, yd], dim=1)
            
            ########## 多尺度 MSE PSNR 损失
            loss_content =  criterion_char(label_img,pred_img[2]) + \
                            criterion_char(pred_img[1],label_img2) + \
                            criterion_char(pred_img[0], label_img4)
            
            pred_sino = A(pred_img[2])
            pred_sino = filters(pred_sino)
            loss_meas_domain =  criterionL1(pred_sino,filters(sino_meas,'ramp')) 
            ##  多尺度 FFT 频域 损失
            label_fft2 = torch.fft.fft2(label_img4, dim=(-2, -1))
            label_fft2 = torch.stack((label_fft2.real, label_fft2.imag), -1)
            pred_fft2 = torch.fft.fft2(pred_img[0], dim=(-2, -1))
            pred_fft2 = torch.stack((pred_fft2.real, pred_fft2.imag), -1)

            label_fft3 = torch.fft.fft2(label_img2, dim=(-2, -1))
            label_fft3 = torch.stack((label_fft3.real, label_fft3.imag), -1)
            pred_fft3 = torch.fft.fft2(pred_img[1], dim=(-2, -1))
            pred_fft3 = torch.stack((pred_fft3.real, pred_fft3.imag), -1)
            
            label_fft4 = torch.fft.fft2(label_img, dim=(-2, -1))
            label_fft4 = torch.stack((label_fft4.real, label_fft4.imag), -1)
            pred_fft4 = torch.fft.fft2(pred_img[2], dim=(-2, -1))
            pred_fft4 = torch.stack((pred_fft4.real, pred_fft4.imag), -1)

            loss_fft =  criterionL1(pred_fft4, label_fft4) + \
                        criterionL1(pred_fft2, label_fft2) + \
                        criterionL1(pred_fft3, label_fft3)
            
            
            loss = loss_content+  0.1*loss_fft +   0.1*loss_meas_domain 

            loss.backward()  # 计算当前张量的梯度
            optimizer.step()  # 更新所有的参数

            iter_total_adder(loss.item())
            iter_pixel_adder(loss_content.item())  # 每次迭代之后

            epoch_total_adder(loss.item())
            epoch_pixel_adder(loss_content.item())  # 内容损失
            

            if (iter_idx + 1) % args.print_freq == 0:  # 每100次迭代保存一次临时的model，显示一次
                lr = check_lr(optimizer)  # 检查lr
                print("Time: %7.4f Epoch: %03d Iter: %4d/%4d LR: %.10f Loss pixel: %7.4f Loss total: %7.4f" % (
                    iter_timer.toc(), epoch_idx, iter_idx + 1, max_iter, lr, iter_pixel_adder.average(),iter_total_adder.average()))
                writer.add_scalar('Pixel Loss', iter_pixel_adder.average(), iter_idx + (epoch_idx - 1) * max_iter)  # 计算像素损失，保存文件中供可视化使用)
                writer.add_scalar('Total Loss', iter_total_adder.average(), iter_idx + (epoch_idx - 1) * max_iter)
                
                iter_timer.tic()
                iter_pixel_adder.reset()  # 每次迭代之后重置
                iter_total_adder.reset()
        overwrite_name = os.path.join(args.model_save_dir, 'model.pkl')
        torch.save({'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'rng_state': torch.get_rng_state(),
                    'epoch': epoch_idx}, overwrite_name)
        
        if epoch_idx % args.save_freq == 0:  # save_freq=100，每100个周期保存一次模型
            save_name = os.path.join(args.model_save_dir, 'model_%d.pkl' % epoch_idx)
            torch.save({'model': model.state_dict()}, save_name)
                       
                        
        print("EPOCH: %02d\nElapsed time: %4.2f min Epoch Pixel Loss: %7.4f Epoch Total Loss: %7.4f" % (
            epoch_idx, epoch_timer.toc(), epoch_pixel_adder.average(),epoch_total_adder.average()))
        
        scheduler.step()  # 时间调度器计数
        if epoch_idx % args.valid_freq == 0:  # 每100个周期计算一次原始数据平均的PSNR
            val_pet, val_pet3, val_loss = _valid(model, valid_loader)  # 计算一下原始数据集的平均峰值信噪比
            print("val_pet==", val_pet)  # 已修改
            print("epoch_idx==", epoch_idx)  # 已修改
            print('%03d epoch \n Average PET PSNR %.2f dB  RMSE %.3f ' % (epoch_idx, val_pet,val_pet3))  # 100个周期的平均峰值信噪比
            # 将 Val Loss 和 Train Loss 写入 TensorBoard，这样你就能直接下载数据画曲线图了
            writer.add_scalar('PET_PSNR', val_pet, epoch_idx)
            writer.add_scalars('Loss_Curve', {
                'Train_Loss': epoch_total_adder.average(), 
                'Valid_Loss': val_loss
            }, epoch_idx)
            if val_pet >= best_psnr:  # 平均的峰值信噪比大于-1,就可以保存模型
                best_psnr = val_pet
                best_epoch = epoch_idx
                torch.save({'model': model.state_dict()}, os.path.join(args.model_save_dir, 'Best.pkl'))
            print("[epoch %d PSNR: %.4f --- best_epoch %d Best_PSNR %.4f]" % (epoch, val_pet, best_epoch, best_psnr))
    save_name = os.path.join(args.model_save_dir, 'Final.pkl')
    torch.save({'model': model.state_dict()}, save_name)