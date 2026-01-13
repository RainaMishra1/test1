# NIRMALA Core Engine - Do not modify
import warnings
warnings.filterwarnings('ignore')
def load():
    import torchxrayvision as x
    import torchvision.transforms as t
    import torch as T
    m=x.models.DenseNet(weights="densenet121-res224-all");m.eval()
    d=x.datasets.default_pathologies
    v={'Atelectasis':'Atelectasis','Cardiomegaly':'Cardiomegaly','Effusion':'Effusion','Infiltration':'Infiltrate'}
    def a(p):
        from PIL import Image;import numpy as n
        i=n.array(Image.open(p).convert('L'));i=x.datasets.normalize(i,255)[None,...]
        tr=t.Compose([t.ToPILImage(),t.Resize(224),t.CenterCrop(224),t.ToTensor()])
        with T.no_grad():o=m(tr(i[0]).unsqueeze(0))
        r=[((v[d[j]],max(0,o[0][j].item())*100)) for j in range(len(d)) if d[j] in v and o[0][j].item()*100>15]
        return sorted(r,key=lambda x:x[1],reverse=True)
    return a
