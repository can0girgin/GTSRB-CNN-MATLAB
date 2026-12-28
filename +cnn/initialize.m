function net = initialize(filters)
% Ağırlıklar He başlangıcıyla küçüktür. Bias değerleri sıfırdan başlar.
if nargin==0, filters = [16 32]; end
f1 = filters(1);
f2 = filters(2);
net.K1 = randn(3,3,3,f1,'single') * sqrt(2/27);
net.b1 = zeros(f1,1,'single');
net.K2 = randn(3,3,f1,f2,'single') * sqrt(2/(9*f1));
net.b2 = zeros(f2,1,'single');
net.W = randn(43,8*8*f2,'single') * sqrt(2/(8*8*f2));
net.b = zeros(43,1,'single');
end
