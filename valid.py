import torch
from utils import Adder
from models.Radon_Transform import A, filters
from evaluation.evaluation_metric import compute_measure
from data.common import transformData
from loss.losses import CharbonnierLoss

transformData = transformData()
def _valid(model, test_loader,):
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.cuda.empty_cache()
    model.eval()
    psnr_adder = Adder()  # 实例化一个类(对象)
    rmse_adder = Adder()
    val_loss_adder = Adder()

    criterion_char = CharbonnierLoss().cuda()
    criterionL1 = torch.nn.L1Loss().cuda()

    with torch.no_grad():
        print('Start PET Evaluation')  # 对原始数据集进行评估
        for idx,(label, input, modality) in enumerate(test_loader):  # 枚举数据
            input_img = input.type(torch.FloatTensor).cuda()
            label_img = label.type(torch.FloatTensor).cuda()
            modality = modality[0]

            sino_meas = A(input_img)
            pred,_  = model(sino_meas)

            # =======================================================
            # [NEW] Start Validation Loss Calculation 
            # (严格与训练时保持一致)
            # =======================================================
            
            # 1. 多尺度标签准备 (Wavelet)
            ya, (yh, yv, yd) = model.wavedec(label_img)
            label_img2 = torch.cat([ya, yh, yv, yd], dim=1)
            ya2, (yh2, yv2, yd2) = model.wavedec(label_img2)
            label_img4 = torch.cat([ya2, yh2, yv2, yd2], dim=1)

            # 2. 计算多尺度内容损失 (Charbonnier)
            loss_content = criterion_char(label_img, pred[2]) + \
                           criterion_char(pred[1], label_img2) + \
                           criterion_char(pred[0], label_img4)

            # 3. 计算投影域损失 (Sinogram L1)
            pred_sino = A(pred[2])
            pred_sino = filters(pred_sino)
            loss_meas_domain = criterionL1(pred_sino, filters(sino_meas, 'ramp'))

            # 4. 计算频域损失 (FFT L1)
            label_fft4 = torch.stack((torch.fft.fft2(label_img, dim=(-2, -1)).real, torch.fft.fft2(label_img, dim=(-2, -1)).imag), -1)
            pred_fft4 = torch.stack((torch.fft.fft2(pred[2], dim=(-2, -1)).real, torch.fft.fft2(pred[2], dim=(-2, -1)).imag), -1)
            
            label_fft3 = torch.stack((torch.fft.fft2(label_img2, dim=(-2, -1)).real, torch.fft.fft2(label_img2, dim=(-2, -1)).imag), -1)
            pred_fft3 = torch.stack((torch.fft.fft2(pred[1], dim=(-2, -1)).real, torch.fft.fft2(pred[1], dim=(-2, -1)).imag), -1)
            
            label_fft2 = torch.stack((torch.fft.fft2(label_img4, dim=(-2, -1)).real, torch.fft.fft2(label_img4, dim=(-2, -1)).imag), -1)
            pred_fft2 = torch.stack((torch.fft.fft2(pred[0], dim=(-2, -1)).real, torch.fft.fft2(pred[0], dim=(-2, -1)).imag), -1)

            loss_fft = criterionL1(pred_fft4, label_fft4) + \
                       criterionL1(pred_fft3, label_fft3) + \
                       criterionL1(pred_fft2, label_fft2)
            # 5. 汇总并记录 Validation Loss
            val_loss = loss_content + 0.1 * loss_fft + 0.1 * loss_meas_domain
            val_loss_adder(val_loss.item())

            # =======================================================
            # 原有的 PSNR/RMSE 计算流程
            # =======================================================

            pred_clip = pred[2]
            p_numpy = pred_clip[:,1,:,:]#.squeeze(0).squeeze(0)#.cpu().numpy()
            label_numpy = label_img[:,1,:,:].cpu()#.squeeze(0).squeeze(0)#.cpu().numpy()

            gen_img = transformData.denormalize(p_numpy, modality).detach().cpu() 
            
            v_label_pic = transformData.denormalize(label_numpy, modality) 
            
            gen_img = transformData.truncate_test(gen_img, modality) 
            v_label_pic = transformData.truncate_test(v_label_pic, modality) 
            
            data_range = v_label_pic.max()-v_label_pic.min()
            oneEval = compute_measure(gen_img, v_label_pic, data_range = data_range) 
            
            torch.cuda.empty_cache()

            psnr_adder(oneEval[0])
            #ssim_adder(oneEval[1])
            rmse_adder(oneEval[1])

            print('\r%03d' % idx, end=' ')

    print('\n')
    model.train()
    return psnr_adder.average(),rmse_adder.average(), val_loss_adder.average()  # 计算平均PSNR
