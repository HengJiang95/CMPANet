import time
import torch
import scipy.io as scio
from utils import Adder
from data import test_dataloader
from evaluation.evaluation_metric import compute_measure_test
from models.Radon_Transform import A
from data.common import transformData


transformData = transformData()


def _eval(model, args):
    state_dict = torch.load(args.test_model)
    model.load_state_dict(state_dict["model"])

    dataloader = test_dataloader(args)

    torch.cuda.empty_cache()
    adder = Adder()
    model.eval()

    with torch.no_grad():
        psnr_adder = Adder()
        ssim_adder = Adder()
        nmse_adder = Adder()

        # 硬件预热
        for iter_idx, (label, input, modality) in enumerate(dataloader):
            input_img = input.type(torch.FloatTensor).cuda()
            sino_meas = A(input_img)

            tm = time.time()
            _ = model(sino_meas)
            _ = time.time() - tm

            if iter_idx == 20:
                break

        out = []
        gt = []

        # 主评估循环
        for iter_idx, (label, input, modality) in enumerate(dataloader):
            input_img = input.type(torch.FloatTensor).cuda()
            label_img = label.type(torch.FloatTensor)
            modality = modality[0]

            sino_meas = A(input_img)

            tm = time.time()
            pred, _ = model(sino_meas)
            elapsed = time.time() - tm
            adder(elapsed)

            pred_clip = pred[2]
            pred_numpy = pred_clip[:, 1, :, :]
            label_numpy = label_img[:, 1, :, :]

            gen_img = transformData.denormalize(pred_numpy, modality).detach().cpu()
            v_label_pic = transformData.denormalize(label_numpy, modality)
            gen_img = transformData.truncate_test(gen_img, modality)
            v_label_pic = transformData.truncate_test(v_label_pic, modality)

            out.append(gen_img)
            gt.append(v_label_pic)

            data_range = v_label_pic.max() - v_label_pic.min()
            oneEval = compute_measure_test(
                gen_img,
                v_label_pic,
                data_range=data_range
            )

            psnr_adder(oneEval[0])
            ssim_adder(oneEval[1])
            nmse_adder(oneEval[2])

            print(
                "%d iter PSNR: %.2f SSIM: %.3F time: %f"
                % (iter_idx + 1, oneEval[0], oneEval[1], elapsed)
            )

        finout = torch.cat(out, dim=0)
        gto = torch.cat(gt, dim=0)

        res = finout.squeeze(0).squeeze(1).cpu().numpy()
        truth = gto.squeeze(0).squeeze(1).cpu().numpy()

        scio.savemat(
            args.result_dir + "/results.mat",
            {
                "truth": truth,
                "pred": res
            }
        )

        print("==========================================================")
        print("The average PSNR is %.2f dB" % (psnr_adder.average()))
        print("The average SSIM is %.3f" % (ssim_adder.average()))
        print("The average NMSE is %.3f " % (nmse_adder.average()))
        print("Average time: %f" % adder.average())
        print("==========================================================")
