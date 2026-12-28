function [classId,top3] = predict_sign(input,mode,showFigure)
% predict_sign(1)                    Use the first image listed in Test.csv.
% predict_sign('sign.png','full')    Classify one cropped traffic sign.
% predict_sign(17,'demo',false)       Run without opening a figure.
if nargin<1, input=1; end
if nargin<2, mode='full'; end
if nargin<3, showFigure=true; end
mode=validatestring(mode,{'full','demo'});
root=fileparts(mfilename('fullpath'));
S=load(fullfile(root,'results',mode,'model.mat'),'bestNet');
names=cnn.names();
if isnumeric(input)
    validateattributes(input,{'numeric'},{'integer','scalar','>=',1,'<=',12630});
    [pixels,labels,paths]=prepare_data('Test',root);
    img=pixels(:,:,:,input);
    fprintf('%s | True class: %d (%s)\n',paths(input),labels(input)-1,names(labels(input)));
else
    [rgb,map]=imread(input);
    if ~isempty(map), rgb=uint8(255*ind2rgb(rgb,map)); end
    if isa(rgb,'uint16'), rgb=uint8(double(rgb)/257); end
    img=cnn.resizeRGB(rgb,32);
end
scores=cnn.forward(S.bestNet,cnn.normalize(img));
exps=exp(scores-max(scores));
P=exps/sum(exps);
[probs,order]=sort(P,'descend');
idx=order(1:3);
classId=idx(1)-1;
top3=table(idx-1,names(idx),probs(1:3),'VariableNames',{'ClassId','Sign','Probability'});
disp(top3)
if showFigure
    figure('Color','w','Name','Traffic sign prediction');
    subplot(1,2,1); image(img); axis image off; title('Model input')
    subplot(1,2,2); barh(100*probs(1:3))
    set(gca,'YDir','reverse','YTick',1:3,'YTickLabel',names(idx))
    xlim([0 100]); xlabel('Softmax (%)'); title('Top three predictions')
end
end
