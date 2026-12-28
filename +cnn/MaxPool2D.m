classdef MaxPool2D
    % Use nonoverlapping 2x2 windows with stride 2. The first maximum wins ties.
    methods (Static)
        function [Y,cache] = forward(X)
            [h,w,c,n] = size(X);
            assert(mod(h,2)==0 && mod(w,2)==0,'Max pooling requires even height and width.');
            blocks = reshape(X,2,h/2,2,w/2,c,n);
            blocks = reshape(permute(blocks,[1 3 2 4 5 6]),4,[]);
            [v,who] = max(blocks,[],1);
            Y = reshape(v,h/2,w/2,c,n);
            cache = uint8(who);
        end
        function dX = backward(dY,cache)
            [h,w,c,n] = size(dY);
            dBlocks = zeros(4,numel(dY),'like',dY);
            winners = double(cache(:)) + (0:numel(dY)-1)'*4;
            dBlocks(winners) = dY(:);
            blocks = reshape(dBlocks,2,2,h,w,c,n);
            dX = reshape(permute(blocks,[1 3 2 4 5 6]),2*h,2*w,c,n);
        end
    end
end
