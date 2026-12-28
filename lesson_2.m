%% 1. Select a real sign. The image index and class ID have different meanings.
clearvars
cd(fileparts(mfilename('fullpath')))
[X,y,paths] = prepare_data('Test');
idx = find(y==15,1);   % GTSRB 14 = Stop, MATLAB index 15
img = X(:,:,:,idx);
disp(paths(idx))
names = cnn.names();
disp(names(y(idx)))
figure('Name','CNN layers','Color','w')
subplot(2,3,1); image(img); axis image off; title('32×32 RGB')

%% 2. Load the trained model and choose one location in a feature map.
S = load(fullfile('results','full','model.mat'));
net = S.bestNet;
input = cnn.normalize(img);
[scores,r] = cnn.forward(net,input);
f = 1; i = 13; j = 14;   % Change these indices to explore other filters and locations.
K = net.K1(:,:,:,f);
patch = input(i-1:i+1,j-1:j+1,:);
% Compute the dot product for each color channel and add the bias once.
rgbTerms = squeeze(sum(patch .* K,[1 2]))
manual = sum(rgbTerms) + net.b1(f)
fromNetwork = r.Z1(i,j,f)
assert(abs(manual-fromNetwork)<1e-4)

%% 3. Where does this filter respond most strongly?
subplot(2,3,2); imagesc(r.Z1(:,:,f)); axis image off; title('Conv1')
subplot(2,3,3); imagesc(r.A1(:,:,f)); axis image off; title('ReLU')
subplot(2,3,4); imagesc(r.P1(:,:,f)); axis image off; title('16×16 pooling')
subplot(2,3,5); imagesc(r.P2(:,:,f)); axis image off; title('8×8 pooling')
% Each subplot has its own color scale. Compare the actual values below.
disp([r.Z1(i,j,f),r.A1(i,j,f)])
disp(size(r.flat))

%% 4. Convert 43 scores into probabilities and pick the largest.
[L,P,dScores] = cnn.loss(scores,y(idx));
[prob,guess] = max(P);
fprintf('True: %s | Predicted: %s | Softmax: %.2f%% | Loss: %.5f\n', ...
    names(y(idx)),names(guess),100*prob,L)
subplot(2,3,6); bar(0:42,P); xlim([-1 43]); xlabel('ClassId'); title('Softmax')

%% 5. How does the loss affect the weights of the first filter?
g = cnn.backward(net,r,dScores);
disp('Red channel of the first filter: weights and gradients')
disp(K(:,:,1))
disp(g.K1(:,:,1,f))
% This example computes gradients on a test image without updating the model.
