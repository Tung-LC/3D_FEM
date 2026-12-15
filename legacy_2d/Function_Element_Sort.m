function ElementPara = Function_Element_Sort(elminput)
%輸入形式為 [元素編號 開始節點 結束節點 面積...之類的放後面 ; 元素編號 開始節點 結束節點 面積...之類.....]
%這個方程式是將元素編號與性質從1排序到最後才輸出
%主要是為了讓輸入的元素可以不用排順序輸入,只要有建立好編號就好
%由董亮辰編撰與製作
ElmNum = length(elminput(:,1));%找有幾個輸入的元素
Elmlength = length(elminput(1,:));%找輸入的元素有多少個屬性
ElementPara = zeros(ElmNum , Elmlength);%建立要回傳的矩陣大小

for elmnum = 1:1:ElmNum
    %ElementPara(K,:) = elminput(1,:); , K為nodeinput的節點編號
    eval(['ElementPara(',int2str(elminput(elmnum,1)),',:)=',...
        'elminput(',int2str(elmnum),',:);']);
end
for elmnum = 1:1:ElmNum
    if( ElementPara(elmnum,1) == 0)
        disp('Element Input wrong , number of elements is not equal to element numbering');
        disp('Maybe have 2 or more same numbering');
    end
end