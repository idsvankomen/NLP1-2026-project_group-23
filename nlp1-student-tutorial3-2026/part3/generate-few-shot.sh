#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME="home/ids/AI/NLP1/nlp1-student-tutorial3-2026/"
INSTRUCTION_TYPE="few-shot"
MODEL_NAME="qwen-0.5b-instruct"
INPUT_ID_PATH="data/cross_validation_sets_emotions.pkl"
OUTPUT_ID_PATH="predictions/few-shot/inst2/10-random"
FEW_SHOT_SETTINGS="10-random"


echo "Activating environment"
#Add the path to the virtual environment you have created
source ~/envs/nlp1-2026/bin/activate

echo "Executing python script"
# In order to generate the in-distribution predictions
python3 utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" \
  --few_shot_settings "${FEW_SHOT_SETTINGS}"

date '+[%H:%M:%S-%d/%m/%y]'
