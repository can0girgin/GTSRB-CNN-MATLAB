%% 1. Select one training image from each of eight classes.
clearvars
cd(fileparts(mfilename('fullpath')))
rng(494,'twister')
[X,y] = prepare_data('Train');
ids = zeros(1,8);
for c = 1:8
    ids(c) = find(y==c,1);
end
batch = cnn.normalize(X(:,:,:,ids));
labels = y(ids);
net = cnn.initialize();
state = [];

%% 2. Why is the gradient of the true class score negative for the first image?
[scores,cache] = cnn.forward(net,batch);
[L,P,dScores] = cnn.loss(scores,labels);
% L = mean(-log(probability of the true class))
% Each column is one image. The true class gets (P-1)/8 and the others get P/8.
disp([P(:,1),dScores(:,1)])
assert(abs(dScores(labels(1),1)-(P(labels(1),1)-1)/8)<1e-6)

%% 3. Repeat the same batch. Track the loss and one filter.
% Can the network memorize these eight examples? Use held-out images to measure generalization.
initialFilter = net.K1(:,:,1,1);
lossHistory = zeros(21,1);
for step = 0:20
    [scores,cache] = cnn.forward(net,batch);
    [L,P,dScores] = cnn.loss(scores,labels);
    lossHistory(step+1) = L;
    [~,guess] = max(P,[],1);
    fprintf('Step %2d | Loss %.4f | Correct %d/8\n',step,L,sum(guess==labels))
    if step==20, break; end
    g = cnn.backward(net,cache,dScores);
    [net,state] = cnn.adam(net,g,state,0.001);
end
disp('Red channel of the first filter before and after training')
disp(initialFilter)
disp(net.K1(:,:,1,1))
figure('Color','w')
plot(0:20,lossHistory,'-o'); grid on
xlabel('Weight updates'); ylabel('Mean loss')
% This network stays in memory. The saved weights remain unchanged.
