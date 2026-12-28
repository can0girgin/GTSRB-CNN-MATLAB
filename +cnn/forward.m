function [scores,r] = forward(net,X)
% Boyut sırası: yükseklik, genişlik, kanal, görüntü sayısı.
% r ara değerleri saklar. backward, her işlemi ters sırayla ziyaret edecek.
assert(size(X,1)==32 && size(X,2)==32 && size(X,3)==3,'32x32 RGB girişi gerekiyor.');
r.X = X;
[r.Z1,r.patch1] = cnn.Conv2D.forward(X,net.K1,net.b1,1,1);
r.A1 = cnn.ReLU.forward(r.Z1);
[r.P1,r.where1] = cnn.MaxPool2D.forward(r.A1);

[r.Z2,r.patch2] = cnn.Conv2D.forward(r.P1,net.K2,net.b2,1,1);
r.A2 = cnn.ReLU.forward(r.Z2);
[r.P2,r.where2] = cnn.MaxPool2D.forward(r.A2);

% Her görüntü tek sütuna dönüşür. Örnek ağda 8*8*32 = 2048 değer.
r.flat = reshape(r.P2,[],size(X,4));
scores = net.W * r.flat + net.b;  % 43 x N
end
