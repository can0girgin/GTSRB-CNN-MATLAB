function [L,P,dScores] = loss(scores,labels)
% Each column represents one image. MATLAB class indices start at 1.
n = size(scores,2);
labels = double(labels(:).');
assert(numel(labels)==n && all(labels>=1 & labels<=size(scores,1) & labels==fix(labels)), ...
    'Each image requires a valid class index.');
shifted = scores - max(scores,[],1);
exps = exp(shifted);
denom = sum(exps,1);
P = exps ./ denom;
correct = sub2ind(size(scores),labels,1:n);
L = mean(log(denom)-shifted(correct));
% Softmax cross-entropy gradient: (P - one_hot) / N.
dScores = P;
dScores(correct) = dScores(correct)-1;
dScores = dScores/n;
end
