%% Run this script to use the pretrained model.
cd(fileparts(mfilename('fullpath')))
% Try another test image by changing 1 to 17 or 300.
if isfile(fullfile('data','Test_32.mat')) || isfile(fullfile('data','GTSRB.zip')) || isfile(fullfile('data','Test.csv'))
    [classId,top3] = predict_sign(1,'full',true);
else
    [file,folder] = uigetfile({'*.png;*.jpg;*.jpeg','Traffic sign (PNG, JPEG)'},'Select a single traffic sign');
    if isequal(file,0), return; end
    [classId,top3] = predict_sign(fullfile(folder,file),'full',true);
end

%% Each row in the training history represents one epoch.
disp(readtable(fullfile('results','full','history.csv')))
disp(readtable(fullfile('results','full','metrics.csv')))

%% Open each lesson in the MATLAB editor and press Ctrl+Enter to run one section at a time.
% lesson_1.m   Slide a filter over a small matrix by hand.
% lesson_2.m   Follow a stop sign through the network.
% lesson_3.m   Watch the weights change as the network learns eight images.
