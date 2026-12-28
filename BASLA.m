%% Bu dosyayı Run ile çalıştır. Hazır modeli kullanır.
cd(fileparts(mfilename('fullpath')))
% 1, test listesinin ilk fotoğrafı. 1 yerine 17 veya 300 de deneyebilirsin.
if isfile(fullfile('data','Test_32.mat')) || isfile(fullfile('data','GTSRB.zip')) || isfile(fullfile('data','Test.csv'))
    [classId,top3] = predict_sign(1,'full',true);
else
    [file,folder] = uigetfile({'*.png;*.jpg;*.jpeg','Trafik levhası (PNG, JPEG)'},'Tek bir levha seç');
    if isequal(file,0), return; end
    [classId,top3] = predict_sign(fullfile(folder,file),'full',true);
end

%% Eğitim boyunca ne değişti? Her satır bir tam tur.
disp(readtable(fullfile('results','full','history.csv')))
disp(readtable(fullfile('results','full','metrics.csv')))

%% MATLAB editöründe aşağıdaki dosyaları sırayla aç ve Ctrl+Enter ile ilerle.
% ders_1.m   Küçük bir matriste filtreyi elle kaydır.
% ders_2.m   Gerçek bir Dur levhasının ağın içinde izlediği yolu gör.
% ders_3.m   Aynı sekiz fotoğrafta ağırlıkların nasıl değiştiğini izle.
