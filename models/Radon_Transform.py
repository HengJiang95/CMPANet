
from torch_radon import ParallelBeam
import numpy as np


 #######  PET system measurement matrix BrainWeb Dataset
#angles = np.linspace(0, np.pi, 180, endpoint=False)

#pbeam = ParallelBeam(275, angles,volume = (192,192))
############################ SYSU child Dataset ##########
angles = np.linspace(0, np.pi, 256, endpoint=False)

pbeam = ParallelBeam(256, angles,volume = (256,256))


 ##### forward operator 
A = pbeam.forward

filters = pbeam.filter_sinogram

 ##### backforward operator 
AT = pbeam.backward
