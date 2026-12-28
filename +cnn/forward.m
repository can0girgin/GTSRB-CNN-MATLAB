function [scores,r] = forward(net,X)
% Dimensions: height, width, channels, batch size.
% Cache intermediate values for the backward pass.
assert(size(X,1)==32 && size(X,2)==32 && size(X,3)==3,'Expected 32x32 RGB images.');
r.X = X;
[r.Z1,r.patch1] = cnn.Conv2D.forward(X,net.K1,net.b1,1,1);
r.A1 = cnn.ReLU.forward(r.Z1);
[r.P1,r.where1] = cnn.MaxPool2D.forward(r.A1);

[r.Z2,r.patch2] = cnn.Conv2D.forward(r.P1,net.K2,net.b2,1,1);
r.A2 = cnn.ReLU.forward(r.Z2);
[r.P2,r.where2] = cnn.MaxPool2D.forward(r.A2);

% Flatten each image into a column of 8*8*32 = 2048 features.
r.flat = reshape(r.P2,[],size(X,4));
scores = net.W * r.flat + net.b;  % 43 x N
end
