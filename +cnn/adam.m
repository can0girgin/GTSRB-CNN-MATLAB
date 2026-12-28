function [net,state] = adam(net,g,state,lr)
% Her parametre için geçmiş gradyanların ve karelerinin üstel ortalamaları.
if isempty(state)
    state.step = 0;
    state.m = struct();
    state.v = struct();
end
state.step = state.step+1;
beta1 = 0.9;
beta2 = 0.999;
names = fieldnames(net);
for j = 1:numel(names)
    name = names{j};
    if state.step==1
        state.m.(name) = zeros(size(net.(name)),'like',net.(name));
        state.v.(name) = zeros(size(net.(name)),'like',net.(name));
    end
    state.m.(name) = beta1*state.m.(name)+(1-beta1)*g.(name);
    state.v.(name) = beta2*state.v.(name)+(1-beta2)*g.(name).^2;
    mHat = state.m.(name)/(1-beta1^state.step);
    vHat = state.v.(name)/(1-beta2^state.step);
    net.(name) = net.(name) - lr*mHat./(sqrt(vHat)+1e-8);
end
end
