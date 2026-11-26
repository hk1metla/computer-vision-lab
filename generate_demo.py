"""Create a synthetic software fixture. No real-road accuracy claim."""
from pathlib import Path
import cv2,numpy as np
out=Path('outputs');out.mkdir(exist_ok=True)
writer=cv2.VideoWriter(str(out/'synthetic.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(640,480))
if not writer.isOpened():raise RuntimeError('No mp4v encoder available')
for t in range(150):
    frame=np.full((480,640,3),30,dtype=np.uint8)
    if 25<=t<=140:
        y=int(440-(t-25)*3.4);cv2.rectangle(frame,(200,y),(280,y+45),(220,220,220),-1)
    writer.write(frame)
writer.release();print(out/'synthetic.mp4')
