function result = evaluate(net,X,y,ids)
% Rows are true classes and columns are predicted classes.
ids = ids(:).';
pred = zeros(1,numel(ids));
confidence = zeros(1,numel(ids));
total = 0;
for j=1:64:numel(ids)
    loc = j:min(j+63,numel(ids));
    batch = ids(loc);
    scores = cnn.forward(net,cnn.normalize(X(:,:,:,batch)));
    [batchLoss,P] = cnn.loss(scores,y(batch));
    [confidence(loc),pred(loc)] = max(P,[],1);
    total = total + double(batchLoss)*numel(batch);
end
truth = double(reshape(y(ids),[],1));
C = accumarray([truth,pred(:)],1,[43,43]);
tp = diag(C);
support = sum(C,2);
predicted = sum(C,1).';
result.loss = total/numel(ids);
result.accuracy = sum(tp)/numel(ids);
result.C = C;
result.precision = tp./max(predicted,1);
result.recall = tp./max(support,1);
result.f1 = 2*tp./max(support+predicted,1);
result.macroF1 = mean(result.f1);
result.pred = pred;
result.confidence = confidence;
end
