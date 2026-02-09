model_name=UniDRQC

root_path_name=./dataset/
data_path_name=electricity.csv
model_id_name=Electricity
data_name=custom
learning_rate=0.003

seq_len=96
for pred_len in 96 192 336 720
do
for random_seed in 2025
do
    CUDA_VISIBLE_DEVICES=0 python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 321 \
      --cycle 168 \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size 32 --learning_rate $learning_rate --random_seed $random_seed \
      >logs/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_'$learning_rate.log 2>&1 &
done
done


