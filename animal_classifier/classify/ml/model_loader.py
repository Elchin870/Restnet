import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image


class ImageNetAnimalClassifier():
    def __init__(self, model_type="L"):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        if model_type == "L":
            weights = models.EfficientNet_V2_L_Weights.IMAGENET1K_V1
            self.model = models.efficientnet_v2_l(weights=weights)
        else:
            weights = models.EfficientNet_V2_M_Weights.IMAGENET1K_V1
            self.model = models.efficientnet_v2_m(weights=weights)

        self.model.eval()
        self.model.to(self.device)

        self.idx_to_label = weights.meta["categories"]
        self.transform = weights.transforms()

    def predict(self, image_path, topk=5):
        with Image.open(image_path) as img:
            img = img.convert("RGB")

        img_t = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(img_t)
            probs = F.softmax(output, dim=1)[0]

        top_probs, top_idxs = torch.topk(probs, topk)
        top_probs = top_probs.cpu().numpy()
        top_idxs = top_idxs.cpu().numpy()

        results = []
        for p, idx in zip(top_probs, top_idxs):
            label = self.idx_to_label[idx]
            results.append((label, float(p * 100)))
        return results

