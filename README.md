conda create -n surfacegs python=3.9
conda activate surfacegs

pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt --no-build-isolation


python render_from_3dgs.py
python partition_for_scene.py
python partition_training.py
