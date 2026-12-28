function [net,history] = train_gtsrb(mode,epochs)
% train_gtsrb('demo',3)  -> küçük eğitim örneği, yine 43 sınıf.
% train_gtsrb('full',12) -> tüm eğitim serileriyle deney.
% Test görüntüleri ve etiketleri bu dosyada kullanılmaz.
if nargin<1, mode='demo'; end
mode = validatestring(mode,{'demo','full'});
if nargin<2
    if strcmp(mode,'demo'), epochs=5; else, epochs=12; end
end
validateattributes(epochs,{'numeric'},{'scalar','integer','positive','finite'});
root = fileparts(mfilename('fullpath'));
out = fullfile(root,'results',mode);
if ~isfolder(out), mkdir(out); end
seed = 494;
rng(seed,'twister');
[X,y,paths] = prepare_data('Train',root);
[trainIdx,valIdx,track] = cnn.splitTracks(paths,y,mode,seed);
batchSize=64;
lr=0.001;
net=cnn.initialize();
state=[];
bestLoss=Inf;
bestEpoch=0;
history=table((1:epochs)',zeros(epochs,1),zeros(epochs,1),zeros(epochs,1),zeros(epochs,1), ...
    'VariableNames',{'Epoch','TrainLoss','TrainAccuracy','ValLoss','ValAccuracy'});
fprintf('%s: eğitim %d, doğrulama %d, ortak seri %d\n',mode,numel(trainIdx),numel(valIdx), ...
    numel(intersect(track(trainIdx),track(valIdx))));
for epoch=1:epochs
    ticEpoch=tic;
    order=trainIdx(randperm(numel(trainIdx)));
    totalLoss=0;
    correct=0;
    for start=1:batchSize:numel(order)
        ids=order(start:min(start+batchSize-1,numel(order)));
        % 1. Görüntüler ve doğru sınıflar
        batch=cnn.normalize(X(:,:,:,ids));
        labels=y(ids);
        % 2. İleri yayılım ve hata
        [scores,cache]=cnn.forward(net,batch);
        [loss,P,dScores]=cnn.loss(scores,labels);
        assert(isfinite(loss),'Kayıp sonlu değil. Öğrenme hızını kontrol et.');
        % 3. Geri yayılım ve ağırlık güncellemesi
        grad=cnn.backward(net,cache,dScores);
        [net,state]=cnn.adam(net,grad,state,lr);
        [~,guess]=max(P,[],1);
        correct=correct+sum(guess==labels);
        totalLoss=totalLoss+double(loss)*numel(ids);
    end
    val=cnn.evaluate(net,X,y,valIdx);
    history.TrainLoss(epoch)=totalLoss/numel(trainIdx);
    history.TrainAccuracy(epoch)=correct/numel(trainIdx);
    history.ValLoss(epoch)=val.loss;
    history.ValAccuracy(epoch)=val.accuracy;
    if val.loss<bestLoss
        bestLoss=val.loss;
        bestEpoch=epoch;
        bestNet=net;
        bestVal=val;
    end
    fprintf('Epoch %d/%d | loss %.4f | train %.2f%% | val %.2f%% | %.1f s\n', ...
        epoch,epochs,history.TrainLoss(epoch),100*history.TrainAccuracy(epoch),100*val.accuracy,toc(ticEpoch));
    % Ara kayıt, eğitimi yarıda kesersen tamamlanan son turun en iyi ağını korur.
    runInfo=struct('mode',mode,'seed',seed,'batchSize',batchSize,'lr',lr, ...
        'bestEpoch',bestEpoch,'trainCount',numel(trainIdx),'valCount',numel(valIdx));
    checkpoint=fullfile(out,'checkpoint.mat');
    save(checkpoint,'bestNet','runInfo','bestVal','trainIdx','valIdx');
    writetable(history(1:epoch,:),fullfile(out,'history.csv'));
end
net=bestNet;
movefile(checkpoint,fullfile(out,'model.mat'),'f');
fprintf('En düşük doğrulama kaybı: tur %d. Ağırlıklar results/%s/model.mat içinde.\n',bestEpoch,mode);
end
