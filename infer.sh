
#python segnet.py train --data . --epochs 50 --lr 0.01 --input-size 256 --out model.pkl --gpu
#python segnet.py infer --model model.pkl --image f1.jpeg --out mask.png --gpu


python segnet.py train --data . --epochs 200 --lr 0.05 --input-size 256 --out model.pkl --gpu

python segnet.py infer --model model.pkl --image f1.jpeg --out mask.png --overlay overlay.png --gpu
