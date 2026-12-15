function [ElmPara_Node , Length] = Function_Make_ElementPara_with_NodePara(ElmPara , NodePara)
%將原本是編號的元素參數,參照節點參數去形成新的元素參數,但裡面是X Y (Z)座標
%[ node1 node2 ...] --> [x1 y1 (z1) x2 y2 (z2).....]
%由董亮辰編撰與製作
ElmNum = length(ElmPara(:,1));
ElmL = length(ElmPara(1,:));%找到有幾個屬性 前3個分別為 編號 節點1 節點2
NodeL = length(NodePara(1,:))-1;%判斷節點是二維還是三為用
ElmPara_Node = zeros(ElmNum , (ElmL-3+2*NodeL));%建立回傳的矩陣
Length = zeros(1,ElmNum);

if(NodeL > 3 || NodeL <2)
    disp('NodePara dimensions are wrong , please input 2D or 3D');
end

if (NodeL == 2)
    for elmnum = 1:1:ElmNum
        %ElmPara_Node(1,:) = [NodePara(ElmPara(1,2),2),NodePara(ElmPara(1,2),3), NodePara(ElmPara(1,3),2),...
        %NodePara(ElmPara(1,3),3) , ElmPara(1,4:ElmL)]
        %L =
        %sqrt((NodePara(ElmPara(1,3),2)-NodePara(ElmPara(1,2),2))^2+...
        %(NodePara(ElmPara(1,3),3)-NodePara(ElmPara(1,2),3))^2)
        %Length(1) = L;
        eval(['L = sqrt((NodePara(ElmPara(',int2str(elmnum),',3),2)-','NodePara(ElmPara(',int2str(elmnum),',2),2))^2+',...
            '(NodePara(ElmPara(',int2str(elmnum),',3),3)-',' NodePara(ElmPara(',int2str(elmnum),',2),3))^2);']);
        eval(['Length(',int2str(elmnum),')=L;']);
        eval(['ElmPara_Node(',int2str(elmnum),',:) = [ NodePara(ElmPara(',int2str(elmnum),',2),2)',...
            ', NodePara(ElmPara(',int2str(elmnum),',2),3)',', NodePara(ElmPara(',int2str(elmnum),',3),2)',...
            ', NodePara(ElmPara(',int2str(elmnum),',3),3)',',', num2str(ElmPara(elmnum,4:ElmL)),'];']);
    end
end
if (NodeL ==3)
    for elmnum = 1:1:ElmNum
        %ElmPara_Node(1,:) = [NodePara(ElmPara(1,2),2),NodePara(ElmPara(1,2),3),),NodePara(ElmPara(1,2),4),...
        %NodePara(ElmPara(1,3),2),NodePara(ElmPara(1,3),3) ,),NodePara(ElmPara(1,3),4), ElmPara(1,4:ElmL)]
        eval(['ElmPara_Node(',int2str(elmnum),',:) = [ NodePara(ElmPara(',int2str(elmnum),',2),2)',...
            ', NodePara(ElmPara(',int2str(elmnum),',2),3)',', NodePara(ElmPara(',int2str(elmnum),',2),4)',...
            ', NodePara(ElmPara(',int2str(elmnum),',3),2)',', NodePara(ElmPara(',int2str(elmnum),',3),3)',...
            ', NodePara(ElmPara(',int2str(elmnum),',3),4)',',', num2str(ElmPara(elmnum,4:ElmL)),'];']);
        eval(['L = sqrt((NodePara(ElmPara(',int2str(elmnum),',3),2)-','NodePara(ElmPara(',int2str(elmnum),',2),2))^2+',...
            '(NodePara(ElmPara(',int2str(elmnum),',3),3)-','NodePara(ElmPara(',int2str(elmnum),',2),3))^2+',...
            '(NodePara(ElmPara(',int2str(elmnum),',3),4)-','NodePara(ElmPara(',int2str(elmnum),',2),4))^2);']);
        eval(['Length(',int2str(elmnum),')=L;']);
    end
end