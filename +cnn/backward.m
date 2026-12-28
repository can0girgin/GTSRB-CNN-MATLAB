function g = backward(net,r,dScores)
% Apply the chain rule from the classifier through the second and first convolution blocks.
g.W = dScores * r.flat.';
g.b = sum(dScores,2);
dFlat = net.W.' * dScores;
dP2 = reshape(dFlat,size(r.P2));

dA2 = cnn.MaxPool2D.backward(dP2,r.where2);
dZ2 = cnn.ReLU.backward(dA2,r.Z2);
[g.K2,g.b2,dP1] = cnn.Conv2D.backward(dZ2,r.P1,net.K2,1,1,r.patch2);

dA1 = cnn.MaxPool2D.backward(dP1,r.where1);
dZ1 = cnn.ReLU.backward(dA1,r.Z1);
[g.K1,g.b1] = cnn.Conv2D.backward(dZ1,r.X,net.K1,1,1,r.patch1);
end
