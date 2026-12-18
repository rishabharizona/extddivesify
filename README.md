# Explaining EMG activity predictions with SHAP

Which sensors and time steps affect a classifier’s decision when it encounters a new person? This PyTorch extension of DIVERSIFY trains on EMG signals, visualizes feature contributions and measures how predictions change when important time steps are shuffled.

[Training and evaluation code](diversify/train.py) · [Related UCI-HAR notebook](https://github.com/UCIHARadded/newuci/blob/main/diversify/Diversify_UCI_HAR.ipynb)

## Reading the outputs

| Output | Question |
| --- | --- |
| `training_metrics_plot.png` | How do training, validation and target accuracy evolve? |
| `confusion_matrix.png` | Which activities does the model confuse? |
| `confidence_drop_per_class.png` | Which classes lose confidence after perturbation? |

SHAP values describe model behavior. A large attribution alone does not establish that a sensor causes an activity.

![Project illustration from the original capstone](https://github.com/user-attachments/assets/33673366-109a-42d6-9af7-ead8718983df)

## Run an EMG experiment

Start from the repository root in an isolated Python environment with CUDA-enabled PyTorch. The scripts call CUDA directly. Install dependencies compatible with your CUDA build. These are research scripts and the commands below are historical configurations.

```bash
cd diversify
python -m pip install numpy scipy scikit-learn pandas matplotlib seaborn shap plotly tqdm torchvision
```

Extract the [EMG archive](https://wjdcloud.blob.core.windows.net/dataset/diversity_emg.zip) so that the working directory contains `data/emg/`. Start with environment 0.

```bash
python train.py --data_dir ./data/ \
  --task cross_people --test_envs 0 --dataset emg \
  --algorithm diversify --latent_domain_num 10 --alpha1 1.0 --alpha 1.0 --lam 0.0 \
  --local_epoch 3 --max_epoch 1 --lr 0.01 \
  --output ./data/train_output/act/cross_people-emg-Diversify-0-10-1-1-0-3-50-0.01 --enable_shap
```

<details>
<summary>Additional configurations for environments 1–3</summary>

```bash
python train.py --data_dir ./data/ --task cross_people --test_envs 1 --dataset emg --algorithm diversify --latent_domain_num 2 --alpha1 0.1 --alpha 10.0 --lam 0.0 --local_epoch 10 --max_epoch 2 --lr 0.01 --output ./data/train_output/act/cross_people-emg-Diversify-1-2-0.1-10-0-10-15-0.01 --enable_shap

python train.py --data_dir ./data/ --task cross_people --test_envs 2 --dataset emg --algorithm diversify --latent_domain_num 20 --alpha1 0.5 --alpha 1.0 --lam 0.0 --local_epoch 1 --max_epoch 2 --lr 0.01 --output ./data/train_output/act/cross_people-emg-Diversify-2-20-0.5-1-0-1-150-0.01 --enable_shap

python train.py --data_dir ./data/ --task cross_people --test_envs 3 --dataset emg --algorithm diversify --latent_domain_num 5 --alpha1 5.0 --alpha 0.1 --lam 0.0 --local_epoch 5 --max_epoch 2 --lr 0.01 --output ./data/train_output/act/cross_people-emg-Diversify-3-5-5-0.1-0-5-30-0.01 --enable_shap
```

</details>

The configurations change multiple hyperparameters. Use fixed settings and separate validation subjects for controlled comparisons.

Based on [DIVERSIFY](https://github.com/microsoft/robustlearn) from *Out-of-Distribution Representation Learning for Time Series Classification* (ICLR 2023).

## License
This project is free for academic and commercial use with attribution.

If using this extended framework, please cite:

	@misc{extdd2025,
	  title={EXT-D-DIVERSIFY: Explainability-Enhanced Domain Generalization},
	  author={Rishabh Gupta et al.},
	  year={2025},
	  note={https://github.com/rishabharizona/extddivesify}
	}

## Contact

E-mail- rishabhgupta8218@gmail.com
