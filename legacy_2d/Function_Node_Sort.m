function NodePara = Function_Node_Sort(nodeinput)
%輸入形式為 [節點編號 節點X 節點Y 節點Z ; 節點編號 節點X 節點Y.....]
%這個方程式是將節點編號從1排序到最後的節點才輸出
%主要是為了讓輸入的節點可以不用排順序輸入,只要有建立好編號就好
%由董亮辰編撰與製作
NodeNumber = length(nodeinput(:,1));%找有幾個輸入的節點
NodeAxis = length(nodeinput(1,:))-1;%找輸入的是三維還是二維座標
NodePara = zeros(NodeNumber , NodeAxis+1);%建立要回傳的矩陣大小

for nodenumber = 1:1:NodeNumber
    %NodePara(K,:) = nodeinput(1,:); , K為nodeinput的節點編號
    eval(['NodePara(',int2str(nodeinput(nodenumber,1)),',:)=',...
        'nodeinput(',int2str(nodenumber),',:);']);
end
for nodenumber = 1:1:NodeNumber
    if( NodePara(nodenumber,1) == 0)
        disp('NodeInput wrong , number of nodes is not equal to node numbering');
        disp('Maybe have 2 or more same numbering');
    end
end