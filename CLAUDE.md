# ARIS project environment (read by run-experiment skill)
gpu: remote
ssh: ssh -p 6422 pzy@10.29.179.101
remote_code_dir: /home/pzy/gtfnet
remote_python: /usr/bin/python3
remote_note: torch 2.11.0+cu128, torchvision 0.26.0, cv2 5.0.0, PIL, numpy. NO pip/pandas/sklearn/yaml.
data_root: /home/pzy/fatigue_distraction_fusion
gpus: 2 (RTX 5090 32GB)
