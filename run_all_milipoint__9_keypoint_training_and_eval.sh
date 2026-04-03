# Full run
date > model_low_train.log 

# DGCNN
echo "Starting DGCNN: train" >> model_low_train.log
./mm train mmr_kp dgcnn --save train_dgcnn__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4
echo "Starting DGCNN: eval" >> model_low_train.log
./mm eval  mmr_kp dgcnn --load train_dgcnn__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4 -v

# MLP
date > model_low_train.log
echo "Starting MLP: train" >> model_low_train.log
./mm train mmr_kp mlp --save train_mlp__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4
echo "Starting MLP: eval" >> model_low_train.log
./mm eval  mmr_kp mlp --load train_mlp__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4 -v

# POINTNET
date > model_low_train.log
echo "Starting POINTNET: train" >> model_low_train.log
./mm train mmr_kp pointnet --save train_pointnet__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4
echo "Starting POINTNETi: eval" >> model_low_train.log
./mm eval  mmr_kp pointnet --load train_pointnet__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4 -v

# POINTRANSFORM
date > model_low_train.log
echo "Starting POINTTRANSFORM: train" >> model_low_train.log
./mm train mmr_kp pointtransformer --save train_pointtransformer__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4
echo "Starting POINTTRANSFORM: eval" >> model_low_train.log
./mm eval  mmr_kp pointtransformer --load train_pointtransformer__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4 -v

# POINTMLP
date > model_low_train.log
echo "Starting POINTMLP: train" >> model_low_train.log
./mm train mmr_kp pointmlp --save train_pointmlp__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4
echo "Starting POINTMLP: eval" >> model_low_train.log
./mm eval  mmr_kp pointmlp --load train_pointmlp__9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_stack_5_point.toml -s auto -a gpu -w 4 -v

date > model_low_train.log
echo "Done!" >> model_low_train.log
