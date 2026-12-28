function test_cnn()
% Run test_cnn to check the layers and gradients without the dataset.
old = rng;
restore = onCleanup(@()rng(old)); %#ok<NASGU>
rng(494,'twister');
X = [1 2 0;5 6 7;9 0 1];
K = [1 2;3 0];
assert(isequal(cnn.Conv2D.forward(X,K,0,0,1),[20 20;44 20]))
assert(isequal(cnn.Conv2D.forward(X,K,0,1,2),[0 6;10 20]))
assert(isequal(cnn.ReLU.forward([-1,0,2]),[0,0,2]))
assert(isequal(cnn.ReLU.backward([2,2,2],[-1,0,2]),[0,0,2]))
assert(isequal(cnn.resizeRGB(uint8(ones(3,2,3)*57),32),repmat(uint8(57),32,32,3)))
[p,m] = cnn.MaxPool2D.forward([7,7;5,1]);
assert(p==7 && isequal(cnn.MaxPool2D.backward(3,m),[3,0;0,0]))
[L,P,dS] = cnn.loss([8000 -8000;-8000 8000],[2 1]);
assert(isfinite(L) && L==16000 && all(sum(P,1)==1) && all(sum(dS,1)==0))

% Estimate the directional derivative with a central difference at x+h and x-h.
% Compare with the analytic gradient to catch indexing mistakes.
for stride = [1 2]
    U = randn(5,6,3,2); W = randn(3,3,3,4); b = randn(4,1);
    [Y,patch] = cnn.Conv2D.forward(U,W,b,1,stride);
    G = randn(size(Y));
    [dW,db,dU] = cnn.Conv2D.backward(G,U,W,1,stride,patch);
    value = @(x,w,bias) sum(cnn.Conv2D.forward(x,w,bias,1,stride).*G,'all');
    check(@(x)value(x,W,b),U,dU,'conv input');
    check(@(w)value(U,w,b),W,dW,'conv weights');
    check(@(bias)value(U,W,bias),b,db,'conv bias');
end
H = randn(6,8,2,3);
[O,loc] = cnn.MaxPool2D.forward(H);
G = randn(size(O));
check(@(x)sum(cnn.MaxPool2D.forward(x).*G,'all'),H,cnn.MaxPool2D.backward(G,loc),'pool');
S = randn(43,4);
[~,~,g] = cnn.loss(S,[1,2,42,43]);
check(@(s)cnn.loss(s,[1,2,42,43]),S,g,'softmax loss')

% Check the entire network in double precision.
net = structfun(@double,cnn.initialize([3 5]),'UniformOutput',false);
imgs = randn(32,32,3,2);
labels = [2 43];
[scores,cache] = cnn.forward(net,imgs);
[~,~,dScores] = cnn.loss(scores,labels);
grad = cnn.backward(net,cache,dScores);
fields=fieldnames(net);
for j=1:numel(fields)
    name=fields{j};
    check(@(v)netLoss(net,name,v,imgs,labels),net.(name),grad.(name),name)
end
fprintf('OK: Layer, gradient and end-to-end chain rule checks passed.\n')
end

function L = netLoss(net,field,value,images,labels)
net.(field)=value;
L=cnn.loss(cnn.forward(net,images),labels);
end

function check(fun,v,grad,name)
step = 1e-6;
direction = randn(size(v));
direction = direction/norm(direction(:));
numeric = (fun(v+step*direction)-fun(v-step*direction))/(2*step);
analytic = sum(grad(:).*direction(:));
delta = abs(numeric-analytic)/max([1,abs(numeric),abs(analytic)]);
fprintf('%-15s  numerical=%10.6f  analytic=%10.6f  difference=%.2e\n',name,numeric,analytic,delta)
assert(delta<1e-6,'Gradient check failed: %s',name)
end
