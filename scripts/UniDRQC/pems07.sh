model_name=QuLTSF

root_path_name=./dataset/
data_path_name=PEMS07.npz
model_id_name=PEMS07
data_name=PEMS
learning_rate=0.003
num_layers=3
num_qubits=16
seq_len=96
for pred_len in 12 
do
for random_seed in 2024
do
    CUDA_VISIBLE_DEVICES=4 python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 883 \
      --cycle 288 \
      --train_epochs 30 \
      --patience 5 \
      --use_revin 0 \
      --itr 1 --batch_size 256 --learning_rate $learning_rate --random_seed $random_seed \
      >logs/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_'$learning_rate'_'$num_qubits'_'$num_layers.log 2>&1 &
done
done
