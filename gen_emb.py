from transformers import SwinModel, AutoImageProcessor
import glob,_pickle as pkl
import torch
from PIL import Image
import requests

model_name = "models--microsoft--swin-tiny-patch4-window7-224/snapshots/d00d478bfaf1f417d34a1186673ad4b4be264c51"
# Load the base model which provides the embeddings
model = SwinModel.from_pretrained(model_name)
image_processor = AutoImageProcessor.from_pretrained(model_name)

# Set model to evaluation mode
model.eval()

# Get the output embeddings
    
imgs = list(glob.glob('/Users/panda/temp/swin/data/data2/*.jpg'))
image_embeddings=[]
with torch.no_grad():
    # Example: Load a sample image
    for idx, img in enumerate(imgs):
        image = Image.open(img)
        # Preprocess the image to model's input format
        inputs = image_processor(images=image, return_tensors="pt")
        outputs = model(**inputs)

        # The 'last_hidden_state' typically refers to the output of the final layer
        # This is a rich, hierarchical feature map
        #image_embedding = outputs.last_hidden_state(dim=1)
        image_embedding = outputs.last_hidden_state.mean(dim=1).flatten().cpu()
        image_embeddings.append(image_embedding)
        # View the shape of the output tensor
        # The shape will be (batch_size, sequence_length, hidden_size)
        # e.g., torch.Size([1, 3136, 1024]) for swin-base-224
        print(f"{idx}, {len(imgs)}")
with open('out.pkl', 'wb') as fw:
    pkl.dump({'imgs':imgs, 'embeddings':image_embeddings}, fw)





