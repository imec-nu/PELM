#!/bin/bash


MODEL_SET="facebook/layerskip-llama3.2-1B facebook/layerskip-llama3-8B facebook/layerskip-llama2-13B" # 
DVFS_SET="pelm"
FAN_SPEED_SET="64 51 38 26"
SEED_SET="42"


for SEED in $SEED_SET
do
    for MODEL in $MODEL_SET
    do
        for DVFS in $DVFS_SET
        do
            for FAN_SPEED in $FAN_SPEED_SET
            do
                
                echo ">>> DVFS: $DVFS, Model: $MODEL, FAN SPEED: $FAN_SPEED, SEED: $SEED"
                
                echo 153 | tee /sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1
                while true
                do
                    temp=$(cat /sys/class/thermal/thermal_zone8/temp)
                    if [ $temp -lt 42500 ]; then
                        break
                    fi
                    sleep 10
                done

                echo $FAN_SPEED | tee /sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1
                echo user_space | tee /sys/class/thermal/thermal_zone8/policy

                GEN_STRATEGY="control_exit_ss"

                python3 experiment.py \
                    --sample_per_dataset 40 \
                    --checkpoint ${MODEL} \
                    --shuffle_within_dataset \
                    --shuffle_across_dataset \
                    --shuffle_across_dataset_granularity 1 \
                    --log_data \
                    --dvfs ${DVFS} \
                    --generation_strategy ${GEN_STRATEGY} \
                    --fan_config ${FAN_SPEED} \
                    --seed ${SEED} \
                    --save_path data/
            done
        done
    done
done



echo 153 | tee /sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1
while true
do
    temp=$(cat /sys/class/thermal/thermal_zone8/temp)
    if [ $temp -lt 42500 ]; then
        break
    fi
    sleep 10
done

echo step_wise | tee /sys/class/thermal/thermal_zone8/policy

echo 60 | tee /sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1
