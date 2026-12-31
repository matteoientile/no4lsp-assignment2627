function test_plot()
% Point 6 reuses the two-dimensional starts and steps from Point 5
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'src'));
folder = fullfile(root,'figures');
if ~isfolder(folder)
    mkdir(folder)
end
R = readtable(fullfile(root,'test_results','random_results.txt'), ...
    'Delimiter','\t','TextType','string');

for problem = ["Diagonal","Non-diagonal"]
    T = R(R.Problem==problem & R.n==2,:);
    assert(height(T)==5)
    if problem=="Diagonal"
        f = @(x) f_diag(x,4);
        xbar = ones(2,1);
        id = 16;
        cg = "NCG-FR";
    else
        f = @f_nondiag;
        xbar = -ones(2,1);
        id = 79;
        cg = "NCG-PR";
    end
    starts = [xbar, [T.Start1(1); T.Start2(1)]];
    methods = ["Modified Newton","NCG","Modified Newton", ...
        "Modified Newton","NCG"];
    paths = cell(2,5);
    for side = 1:2
        for c = 1:5
            [r,~,paths{side,c}] = run_case(problem,starts(:,side), ...
                methods(c),T.hGrad(c),T.hHess(c));
            assert(r.Method==T.Method(c))
            if ~r.Converged
                warning('Check Problem %d, panel %d, case %d',id,side,c)
            end
            if side==2 && r.Iterations~=T.Iterations(c)
                warning('Point 5 iteration count differs for case %d',c)
            end
        end
    end

    % Keep equal units and a common window size for the two panels
    span = 0;
    for side = 1:2
        P = [paths{side,:}];
        lo = min(P,[],2);
        hi = max(P,[],2);
        centre(:,side) = (lo+hi)/2;
        span = max(span,max(hi-lo));
    end
    radius = max(0.1,0.61*span);
    fig = figure('Color','w','Position',[60 60 1050 580]);
    layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
    title(layout,sprintf('Problem %d   |   n = 2',id),'Color','k')
    titles = ["Suggested starting point","Perturbed starting point"];
    labels = ["Newton, exact",cg+", exact","Newton, FD Hessian", ...
        "Newton, both FD",cg+", FD gradient","Start"];
    colours = [0 .25 .55; .75 .23 .04; .05 .62 .73; ...
        .50 .15 .64; .05 .48 .23];
    styles = {'-','-','--',':','--'};
    widths = [3 3 2 2 1.8];

    for side = 1:2
        ax = nexttile(layout);
        u = centre(1,side)+linspace(-radius,radius,180);
        v = centre(2,side)+linspace(-radius,radius,180);
        [U,V] = meshgrid(u,v);
        Z = arrayfun(@(a,b) f([a;b]),U,V);
        z0 = min(Z(:));
        levels = z0+(max(Z(:))-z0)*linspace(0.04,0.98,18).^2;
        contour(ax,U,V,Z,levels,'LineColor',[.79 .80 .82])
        hold(ax,'on')
        lines = gobjects(1,6);
        for c = 1:5
            P = paths{side,c};
            lines(c) = plot(ax,P(1,:),P(2,:),styles{c}, ...
                'Color',colours(c,:),'LineWidth',widths(c));
        end
        lines(6) = plot(ax,starts(1,side),starts(2,side), ...
            'kd','MarkerFaceColor','k','MarkerSize',7);
        axis(ax,'equal')
        xlim(ax,u([1 end]))
        ylim(ax,v([1 end]))
        set(ax,'Color','w','XColor','k','YColor','k','FontSize',11)
        xlabel(ax,'x_1','Color','k')
        ylabel(ax,'x_2','Color','k')
        title(ax,titles(side),'Color','k')
    end
    lg = legend(ax,lines,cellstr(labels),'NumColumns',3, ...
        'FontSize',10,'TextColor','k','Color','w','Box','off');
    lg.Layout.Tile = 'south';
    file = fullfile(folder,sprintf('paths_problem%d_n2.pdf',id));
    exportgraphics(fig,file,'ContentType','vector','BackgroundColor','white')
end
end
