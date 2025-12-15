import numpy as np, os
import _pickle as pkl
from sklearn.metrics.pairwise import cosine_distances,euclidean_distances
with open('out.pkl', 'rb') as f:
    p = pkl.load(f)
imgs, ems = p['imgs'], p['embeddings']
print(imgs.index('/Users/panda/temp/swin/data/data2/1.jpg'))
idx1 = imgs.index('/Users/panda/temp/swin/data/data2/0.jpg')

ems1 = np.stack(ems, 0)

#distance = euclidean_distances(ems1[idx1:idx1+1], ems1)
distance = cosine_distances(ems1[idx1:idx1+1], ems1)
#distance = cosine_distances(ems1[550:551], ems1)
sorts = np.argsort(distance[0])
os.system('rm -rf result;mkdir -p result')
for img in np.array(imgs)[sorts[0:10]]:
    print(img)
    os.system(f'cp -rf {img} result/')
os.system('open result/')
