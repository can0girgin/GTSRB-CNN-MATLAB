%% 1. Compute a single output value using the example in section 8, page 5.
% Run each section with Ctrl+Enter in the MATLAB editor.
% X is the image matrix. K is the filter that slides across it.
clearvars
clc
cd(fileparts(mfilename('fullpath')))
X = [1 2 0; 5 6 7; 9 0 1]
K = [1 2; 3 0]
b = 0;

% Start at the top left. .* multiplies corresponding elements.
patch = X(1:2,1:2)
products = patch .* K
firstValue = sum(products(:)) + b    % 1 + 4 + 15 + 0 = 20

%% 2. Slide the filter. Work out Y(1,2) on paper first.
Y = zeros(2,2);
for i = 1:2
    for j = 1:2
        patch = X(i:i+1,j:j+1);
        Y(i,j) = sum(sum(patch .* K)) + b;
    end
end
disp(Y)
assert(isequal(Y,[20 20;44 20]))
% The training code uses matrix multiplication to compute all positions at once.
assert(isequal(Y,cnn.Conv2D.forward(X,K,b,0,1)))

%% 3. Add one pixel of zero padding on each side and use a stride of two.
Xp = zeros(5);
Xp(2:4,2:4) = X
Yp = cnn.Conv2D.forward(X,K,b,1,2)
% floor((3 + 2*1 - 2) / 2) + 1 = 2
assert(isequal(Yp,[0 6;10 20]))

%% 4. Change the bias to get negative values before ReLU and max pooling.
Z = Y - 25
A = cnn.ReLU.forward(Z)
[P, maxIndex] = cnn.MaxPool2D.forward(A)
% Only the maximum receives the gradient of 1 from the pooled output.
dA = cnn.MaxPool2D.backward(1,maxIndex)
dZ = cnn.ReLU.backward(dA,Z)
[dK,db,dX] = cnn.Conv2D.backward(dZ,X,K,0,1)
% The bottom-left patch [5 6;9 0] wins. This patch gives the filter gradient.
assert(P==19 && isequal(dK,[5 6;9 0]) && db==1)

%% 5. Apply one filter across three channels.
colorImage = cat(3,X,2*X,3*X);
kernel = cat(3,K,K,K);
featureMap = cnn.Conv2D.forward(colorImage,kernel,1,0,1)
assert(isequal(featureMap,6*Y+1))

%% 6. Convert class scores into probabilities.
% This example uses three scores. The full network produces 43.
scores = [2; 1; -1];
trueClass = 1;
[loss,probabilities,dScores] = cnn.loss(scores,trueClass)
assert(abs(sum(probabilities)-1)<1e-12)
