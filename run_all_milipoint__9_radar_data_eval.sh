# Full run
date > model_low_eval.log 

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <filename>"
    exit 1
fi

if [ -f $1 ]; then

	# Convert H5 to PKL
	echo "******************** Starting conversion from H5 to PKL" >> model_low_eval.log
	python convert_h5_to_pkl.py $1 

	# POINTNET
	date > model_low_eval.log
	echo "******************** Starting POINTNET: eval" >> model_low_eval.log
	./mm eval  mmr_kp pointnet --load train_pointnet_9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_pton_radar_data.toml -s auto -a gpu -w 4 -v

	# POINTMLP
	date > model_low_eval.log
	echo "******************** Starting POINTMLP: eval" >> model_low_eval.log
	./mm eval  mmr_kp pointmlp --load train_pointmlp_9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_pton_radar_data.toml -s auto -a gpu -w 4 -v
	python convert_h5_to_pkl_for_mlp.py $1 

	# MLP
	date > model_low_eval.log
	echo "******************** Starting MLP: eval" >> model_low_eval.log
	./mm eval  mmr_kp mlp --load train_mlp_9pts -config --dataset_num_keypoints low ./configs/keypoints/mmr_keypoints_pton_radar_data_mlp.toml -s auto -a gpu -w 4 -v

	# POINTRANSFORM
	date > model_low_eval.log
	echo "******************** Starting POINTTRANSFORM: eval" >> model_low_eval.log
	./mm eval  mmr_kp pointtransformer --load train_pointtransformer_9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_pton_radar_data.toml -s auto -a gpu -w 4 -v

	# DGCNN
	echo "******************** Starting DGCNN: eval" >> model_low_eval.log
	./mm eval  mmr_kp dgcnn --load train_dgcnn_9pts --dataset_num_keypoints low -config ./configs/keypoints/mmr_keypoints_pton_radar_data.toml -s auto -a gpu -w 4 -v

	date > model_low_eval.log
	echo "Done!" >> model_low_eval.log
	
else

	echo "Need to pass exactly one valid HDF5 as input."
	
fi