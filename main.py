from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

classes = ['apple',
           'aquarium_fish',
           'baby',
           'bear',
           'beaver',
           'bed',
           'bee',
           'beetle',
           'bicycle',
           'bottle',
           'bowl',
           'boy',
           'bridge',
           'bus',
           'butterfly',
           'camel',
           'can',
           'castle',
           'caterpillar',
           'cattle',
           'chair',
           'chimpanzee',
           'clock',
           'cloud',
           'cockroach',
           'couch',
           'crab',
           'crocodile',
           'cup',
           'dinosaur',
           'dolphin',
           'elephant',
           'flatfish',
           'forest',
           'fox',
           'girl',
           'hamster',
           'house',
           'kangaroo',
           'keyboard',
           'lamp',
           'lawn_mower',
           'leopard',
           'lion',
           'lizard',
           'lobster',
           'man',
           'maple_tree',
           'motorcycle',
           'mountain',
           'mouse',
           'mushroom',
           'oak_tree',
           'orange',
           'orchid',
           'otter',
           'palm_tree',
           'pear',
           'pickup_truck',
           'pine_tree',
           'plain',
           'plate',
           'poppy',
           'porcupine',
           'possum',
           'rabbit',
           'raccoon',
           'ray',
           'road',
           'rocket',
           'rose',
           'sea',
           'seal',
           'shark',
           'shrew',
           'skunk',
           'skyscraper',
           'snail',
           'snake',
           'spider',
           'squirrel',
           'streetcar',
           'sunflower',
           'sweet_pepper',
           'table',
           'tank',
           'telephone',
           'television',
           'tiger',
           'tractor',
           'train',
           'trout',
           'tulip',
           'turtle',
           'wardrobe',
           'whale',
           'willow_tree',
           'wolf',
           'woman',
           'worm'
           ]

class VGGsmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 100)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()

])


check_image = FastAPI()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_VGGsmall = VGGsmall().to(device)
model_VGGsmall.load_state_dict(torch.load('VGGsmall.pth', map_location=device))
model_VGGsmall.to(device)
model_VGGsmall.eval()


@check_image.post('/predict/')
async def check_picture(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='файл кошулбады!')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model_VGGsmall(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



if __name__ == "__main__":
    uvicorn.run(check_image, host="127.0.0.1", port=8001)