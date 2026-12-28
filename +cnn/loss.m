function [L,P,dScores] = loss(scores,labels)
% Sütun başına bir görüntü. labels, MATLAB için 1'den başlayan sınıf indisleri.
n = size(scores,2);
labels = double(labels(:).');
assert(numel(labels)==n && all(labels>=1 & labels<=size(scores,1) & labels==fix(labels)), ...
    'Her görüntü için geçerli bir sınıf indisi gerekiyor.');
shifted = scores - max(scores,[],1);
exps = exp(shifted);
denom = sum(exps,1);
P = exps ./ denom;
correct = sub2ind(size(scores),labels,1:n);
L = mean(log(denom)-shifted(correct));
% Softmax + çapraz entropi için gradyan (P - one_hot) / N.
dScores = P;
dScores(correct) = dScores(correct)-1;
dScores = dScores/n;
end
