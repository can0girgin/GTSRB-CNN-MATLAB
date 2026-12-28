function [trainIdx,valIdx,track] = splitTracks(paths,y,mode,seed)
% Train/20/00020_00000_00002.png -> Train/20/00020_00000
% Split each class by track to keep frames of the same sign together.
paths = string(paths(:));
group = regexprep(paths,'_[0-9]+\.png$','');
assert(numel(paths)==numel(y) && all(group~=paths),'Expected GTSRB track filenames.');
[~,~,track] = unique(group);
previous = rng;
resetRng = onCleanup(@()rng(previous)); %#ok<NASGU>
rng(seed,'twister');
trainIdx = false(numel(y),1);
valIdx = false(numel(y),1);
for cls=unique(y(:)).'
    ids = unique(track(y(:)==cls));
    ids = ids(randperm(numel(ids)));
    nVal = max(1,round(0.2*numel(ids)));
    assert(numel(ids)>nVal,'Each class needs at least two distinct tracks.');
    nTrain = numel(ids)-nVal;
    switch mode
        case 'demo'
            nTrain=min(3,nTrain); nVal=1;
        case 'full'
            % Use all tracks.
        otherwise
            error('Choose demo or full mode.');
    end
    valIdx = valIdx | ismember(track,ids(1:nVal));
    trainIdx = trainIdx | ismember(track,ids(nVal+(1:nTrain)));
end
assert(isempty(intersect(track(trainIdx),track(valIdx))),'Training and validation tracks overlap.');
trainIdx = find(trainIdx).';
valIdx = find(valIdx).';
end
