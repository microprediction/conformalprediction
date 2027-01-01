source("loss.R"); source("BOA.R"); init_progress<-function(...)1; update_progress<-function(...)1; end_progress<-function(...)1
y<-scan("y.csv",quiet=TRUE); X<-as.matrix(read.csv("X.csv",header=FALSE)); aw<-matrix(1,nrow(X),ncol(X))
for(tau in c(.05,.95)){m<-BOA(y,X,awake=aw,loss.type=list(name="pinball",tau=tau),loss.gradient=TRUE,quiet=TRUE); write.table(cbind(m$prediction,m$weights),paste0("ref",tau,".csv"),sep=",",row.names=FALSE,col.names=FALSE)}
