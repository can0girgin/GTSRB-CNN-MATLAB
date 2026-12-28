function result = evaluate_gtsrb(mode)
% Örnek: result = evaluate_gtsrb('full');
% Model seçimi bittikten sonra ayrı Test.csv üzerindeki sonucu raporla.
if nargin<1, mode='full'; end
mode = validatestring(mode,{'demo','full'});
root=fileparts(mfilename('fullpath'));
out=fullfile(root,'results',mode);
S=load(fullfile(out,'model.mat'),'bestNet','runInfo','bestVal');
[X,y,paths]=prepare_data('Test',root);
result=cnn.evaluate(S.bestNet,X,y,1:numel(y));
names=cnn.names();
assert(numel(names)==43 && sum(result.C,'all')==12630,'Test sayısı veya sınıf sayısı geçersiz.');
fprintf('%s | en iyi tur: %d | doğrulama: %.2f%%\n',mode,S.runInfo.bestEpoch,100*S.bestVal.accuracy);
fprintf('Test: %d / %d doğru | accuracy %.2f%% | macro-F1 %.4f\n', ...
    sum(diag(result.C)),numel(y),100*result.accuracy,result.macroF1);
actual=y(:)-1;
predicted=result.pred(:)-1;
predictions=table(paths(:),actual,predicted,result.confidence(:),actual==predicted, ...
    'VariableNames',{'Path','ActualId','PredictedId','TopProbability','Correct'});
writetable(predictions,fullfile(out,'predictions.csv'));
metrics=table((0:42)',names,sum(result.C,2),result.precision,result.recall,result.f1, ...
    'VariableNames',{'ClassId','Name','Support','Precision','Recall','F1'});
writetable(metrics,fullfile(out,'classes.csv'),'Encoding','UTF-8');
writematrix(result.C,fullfile(out,'confusion.csv'));
report=table(string(mode),S.runInfo.trainCount,S.runInfo.valCount,S.runInfo.bestEpoch, ...
    S.bestVal.accuracy,numel(y),sum(diag(result.C)),result.accuracy,result.macroF1,result.loss, ...
    'VariableNames',{'Mode','TrainN','ValN','BestEpoch','ValAccuracy','TestN','Correct','TestAccuracy','MacroF1','TestLoss'});
writetable(report,fullfile(out,'metrics.csv'));

% Görselleri ekran gerektirmeden kaydet. Satırlar gerçek, sütunlar tahmin.
history=readtable(fullfile(out,'history.csv'));
fig=figure('Visible','off','Color','w','Position',[100 100 1020 420]);
cleanup = onCleanup(@()close(fig)); %#ok<NASGU>
subplot(1,2,1)
plot(history.Epoch,history.TrainLoss,'-o',history.Epoch,history.ValLoss,'-s','LineWidth',1.6)
grid on; xlabel('Epoch'); ylabel('Cross-entropy'); legend('Train','Validation','Location','best')
subplot(1,2,2)
plot(history.Epoch,100*history.TrainAccuracy,'-o',history.Epoch,100*history.ValAccuracy,'-s','LineWidth',1.6)
grid on; xlabel('Epoch'); ylabel('Accuracy (%)'); ylim([0,100]); legend('Train','Validation','Location','best')
exportgraphics(fig,fullfile(out,'learning.png'),'Resolution',150);
clf(fig)
set(fig,'Position',[100 100 800 670])
imagesc(result.C./max(sum(result.C,2),1),[0 1])
axis image; colorbar; colormap(parula(128));
xticks(1:2:43); xticklabels(0:2:42); yticks(1:2:43); yticklabels(0:2:42)
xlabel('Predicted ClassId'); ylabel('True ClassId'); title('Test set: fraction within each true class');
exportgraphics(fig,fullfile(out,'confusion.png'),'Resolution',140);

% Her iki gruptan ilk dört örneği al. Zor örnekler de sunumda görülsün.
clf(fig)
set(fig,'Position',[100 100 1050 510])
for kind=1:2
    matches=find(predictions.Correct==(kind==1),4);
    for j=1:numel(matches)
        i=matches(j);
        subplot(2,4,(kind-1)*4+j)
        image(X(:,:,:,i)); axis image off
        title({sprintf('Test #%d',i),sprintf('True %d   Pred %d',actual(i),predicted(i))});
    end
end
exportgraphics(fig,fullfile(out,'examples.png'),'Resolution',145);
end
